"""XGBoost / Histogram GBDT (XGBRegressor, XGBClassifier, HistGradientBoosting*) for vkmodels.

Implements GPU-accelerated 2nd-order Histogram Gradient Boosting:
- Single pre-binning pass ``B`` into int32 bins uploaded once per fit (native ``NaN`` bin at ``max_bins``)
- Portable Vulkan SPIR-V shared-memory gradient/Hessian histogram accumulation (``_hist_gpu.py``)
- Histogram subtraction trick (builds histograms only on the smaller child, derives larger by ``P - S``)
- 2nd-order Newton-Raphson gradients (``g``) & Hessians (``h``), L2 regularization (``reg_lambda`` / ``l2_regularization``),
  split-loss pruning (``gamma``), depth-wise or best-first leaf-wise growth (``max_leaf_nodes``),
  ``min_samples_leaf``, and optional validation ``early_stopping``
- Native ``NaN`` missing-value default-direction learning at every split
"""

from __future__ import annotations

import heapq
from typing import Any, List, Optional, Tuple
import numpy as np
import vknumbers as vnp

from ._hist_gpu import build_node_histograms, prebin_features
from ._utils import to_gpu_1d, to_gpu_2d
from .metrics import accuracy_score, r2_score


class _XGBNode:
    __slots__ = ("feature", "threshold", "thresh_bin", "default_left", "left", "right", "weight", "gain")

    def __init__(
        self,
        *,
        weight: float = 0.0,
        feature: int = -1,
        threshold: float = 0.0,
        thresh_bin: int = -1,
        default_left: bool = True,
        left: Optional["_XGBNode"] = None,
        right: Optional["_XGBNode"] = None,
        gain: float = 0.0,
    ) -> None:
        self.feature = feature
        self.threshold = threshold
        self.thresh_bin = thresh_bin
        self.default_left = default_left
        self.left = left
        self.right = right
        self.weight = weight
        self.gain = gain


def _xgb_bin_edges(X: np.ndarray, max_bins: int) -> List[np.ndarray]:
    _, d = X.shape
    edges: List[np.ndarray] = []
    qs = np.linspace(0.0, 1.0, max_bins + 1)[1:-1]
    for j in range(d):
        col = X[:, j]
        valid = col[~np.isnan(col)]
        if len(valid) <= 1:
            edges.append(np.empty(0, dtype=np.float32))
            continue
        u = np.unique(valid)
        if len(u) <= max_bins:
            th = np.unique(((u[:-1] + u[1:]) * 0.5).astype(np.float32)) if len(u) > 1 else np.empty(0, dtype=np.float32)
        else:
            th = np.unique(np.quantile(valid, qs).astype(np.float32))
        edges.append(th)
    return edges


class _XGBTree:
    """Single 2nd-order regularized histogram tree with Vulkan GPU histograms & subtraction."""

    def __init__(
        self,
        max_depth: Optional[int] = 6,
        reg_lambda: float = 1.0,
        gamma: float = 0.0,
        min_child_weight: float = 1.0,
        colsample_bytree: float = 1.0,
        min_samples_leaf: int = 1,
        max_leaf_nodes: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.max_depth = 64 if max_depth is None else int(max_depth)
        self.reg_lambda = float(reg_lambda)
        self.gamma = float(gamma)
        self.min_child_weight = float(min_child_weight)
        self.colsample_bytree = float(colsample_bytree)
        self.min_samples_leaf = max(1, int(min_samples_leaf))
        self.max_leaf_nodes = None if max_leaf_nodes is None else max(2, int(max_leaf_nodes))
        self.rng = rng or np.random.default_rng(42)
        self.root: Optional[_XGBNode] = None
        self.feature_importances_: Optional[np.ndarray] = None

    def fit(
        self,
        B_gpu: Optional[vnp.ndarray],
        B_np: np.ndarray,
        g_gpu: Optional[vnp.ndarray],
        h_gpu: Optional[vnp.ndarray],
        g_np: np.ndarray,
        h_np: np.ndarray,
        idx: np.ndarray,
        edges: List[np.ndarray],
        max_bins: int,
        *,
        use_gpu: bool = True,
    ) -> "_XGBTree":
        d = B_np.shape[1]
        self.feature_importances_ = np.zeros(d, dtype=np.float64)
        k_cols = max(1, min(d, int(round(d * self.colsample_bytree))))
        feats = (
            self.rng.choice(d, size=k_cols, replace=False).astype(np.int32)
            if k_cols < d
            else np.arange(d, dtype=np.int32)
        )

        root_hist = build_node_histograms(
            B_gpu, B_np, g_gpu, h_gpu, g_np, h_np, idx, feats, max_bins, use_gpu=use_gpu
        )
        if self.max_leaf_nodes is not None:
            self.root = self._build_leafwise(
                B_gpu, B_np, g_gpu, h_gpu, g_np, h_np, idx, edges, feats, root_hist, max_bins, use_gpu
            )
        else:
            self.root = self._build_depthwise(
                B_gpu, B_np, g_gpu, h_gpu, g_np, h_np, idx, edges, feats, 0, root_hist, max_bins, use_gpu
            )
        return self

    def _can_split_node(self, idx: np.ndarray, depth: int, H_tot: float) -> bool:
        min_n = max(2, 2 * self.min_samples_leaf)
        return (
            depth < self.max_depth
            and len(idx) >= min_n
            and H_tot >= 2.0 * self.min_child_weight
        )

    def _best_split_from_hist(
        self,
        B_np: np.ndarray,
        idx: np.ndarray,
        hist_pair: Tuple[np.ndarray, np.ndarray],
        feats: np.ndarray,
        edges: List[np.ndarray],
        max_bins: int,
        G_tot: float,
        H_tot: float,
    ) -> Tuple[float, int, int, float, bool]:
        G_all, H_all = hist_pair
        lam = self.reg_lambda
        mcw = self.min_child_weight
        msl = self.min_samples_leaf
        n_node = len(idx)
        parent_score = (G_tot * G_tot) / (H_tot + lam)

        best_gain = 0.0
        best_feat = -1
        best_bin = -1
        best_thresh = 0.0
        best_default_left = True
        nan_bin = int(max_bins)

        for k, feat in enumerate(feats):
            j = int(feat)
            th = edges[j]
            n_th = len(th)
            if n_th == 0:
                continue
            nb = n_th + 1

            G_row = G_all[k]
            H_row = H_all[k]
            G_valid = G_row[:nb]
            H_valid = H_row[:nb]
            G_nan = float(G_row[nan_bin])
            H_nan = float(H_row[nan_bin])
            has_nan = (H_nan > 1e-12) or (abs(G_nan) > 1e-12)

            GL_base = np.cumsum(G_valid[:-1])
            HL_base = np.maximum(np.cumsum(H_valid[:-1]), 0.0)
            G_vsum = float(np.sum(G_valid))
            H_vsum = float(np.sum(H_valid))
            GR_base = G_vsum - GL_base
            HR_base = np.maximum(H_vsum - HL_base, 0.0)

            if msl > 1:
                cnt_all = np.bincount(B_np[idx, j], minlength=nan_bin + 1)
                c_nan = int(cnt_all[nan_bin])
                cL_base = np.cumsum(cnt_all[: n_th])
                cR_base = (n_node - c_nan) - cL_base
            else:
                c_nan = 0
                cL_base = cR_base = None

            if has_nan:
                cands = (
                    (GL_base + G_nan, HL_base + H_nan, GR_base, HR_base, True,
                     (cL_base + c_nan) if cL_base is not None else None,
                     cR_base),
                    (GL_base, HL_base, GR_base + G_nan, HR_base + H_nan, False,
                     cL_base,
                     (cR_base + c_nan) if cR_base is not None else None),
                )
            else:
                cands = ((GL_base, HL_base, GR_base, HR_base, True, cL_base, cR_base),)

            for GL, HL, GR, HR, def_left, cL, cR in cands:
                ok = (HL >= mcw) & (HR >= mcw)
                if cL is not None and cR is not None:
                    ok = ok & (cL >= msl) & (cR >= msl)
                if not np.any(ok):
                    continue
                gains = np.full(n_th, -np.inf, dtype=np.float64)
                gains[ok] = 0.5 * (
                    (GL[ok] ** 2) / (HL[ok] + lam)
                    + (GR[ok] ** 2) / (HR[ok] + lam)
                    - parent_score
                ) - self.gamma
                b_i = int(np.argmax(gains))
                if gains[b_i] > best_gain:
                    best_gain = float(gains[b_i])
                    best_feat = j
                    best_bin = b_i
                    best_thresh = float(th[b_i])
                    best_default_left = def_left

        return best_gain, best_feat, best_bin, best_thresh, best_default_left

    def _partition(
        self, B_np: np.ndarray, idx: np.ndarray, feat: int, thresh_bin: int, default_left: bool, max_bins: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        bins_col = B_np[idx, feat]
        if default_left:
            go_left = (bins_col <= thresh_bin) | (bins_col == max_bins)
        else:
            # NaNs sit at nan_bin == max_bins > thresh_bin, so they route right cleanly
            go_left = bins_col <= thresh_bin
        return idx[go_left], idx[~go_left]

    def _build_depthwise(
        self,
        B_gpu: Optional[vnp.ndarray],
        B_np: np.ndarray,
        g_gpu: Optional[vnp.ndarray],
        h_gpu: Optional[vnp.ndarray],
        g_np: np.ndarray,
        h_np: np.ndarray,
        idx: np.ndarray,
        edges: List[np.ndarray],
        feats: np.ndarray,
        depth: int,
        hist_pair: Tuple[np.ndarray, np.ndarray],
        max_bins: int,
        use_gpu: bool,
    ) -> _XGBNode:
        G_tot = float(np.sum(g_np[idx]))
        H_tot = float(np.sum(h_np[idx]))
        lam = self.reg_lambda
        leaf_w = -G_tot / (H_tot + lam)

        if not self._can_split_node(idx, depth, H_tot):
            return _XGBNode(weight=leaf_w)

        gain, feat, b_i, thresh, def_left = self._best_split_from_hist(
            B_np, idx, hist_pair, feats, edges, max_bins, G_tot, H_tot
        )
        if feat == -1 or gain <= 1e-12:
            return _XGBNode(weight=leaf_w)

        left_idx, right_idx = self._partition(B_np, idx, feat, b_i, def_left, max_bins)
        if len(left_idx) < self.min_samples_leaf or len(right_idx) < self.min_samples_leaf:
            return _XGBNode(weight=leaf_w)

        assert self.feature_importances_ is not None
        self.feature_importances_[feat] += gain

        # At max_depth - 1, both children are leaves: skip histogram construction completely
        if depth + 1 >= self.max_depth:
            G_L = float(np.sum(g_np[left_idx]))
            H_L = float(np.sum(h_np[left_idx]))
            G_R = G_tot - G_L
            H_R = max(H_tot - H_L, 0.0)
            return _XGBNode(
                feature=feat,
                threshold=thresh,
                thresh_bin=b_i,
                default_left=def_left,
                left=_XGBNode(weight=-G_L / (H_L + lam)),
                right=_XGBNode(weight=-G_R / (H_R + lam)),
                gain=gain,
            )

        # Histogram Subtraction Trick: only compute histogram for smaller child
        if len(left_idx) <= len(right_idx):
            small_hist = build_node_histograms(
                B_gpu, B_np, g_gpu, h_gpu, g_np, h_np, left_idx, feats, max_bins, use_gpu=use_gpu
            )
            large_hist = (hist_pair[0] - small_hist[0], np.maximum(hist_pair[1] - small_hist[1], 0.0))
            left_hist, right_hist = small_hist, large_hist
        else:
            small_hist = build_node_histograms(
                B_gpu, B_np, g_gpu, h_gpu, g_np, h_np, right_idx, feats, max_bins, use_gpu=use_gpu
            )
            large_hist = (hist_pair[0] - small_hist[0], np.maximum(hist_pair[1] - small_hist[1], 0.0))
            left_hist, right_hist = large_hist, small_hist

        return _XGBNode(
            feature=feat,
            threshold=thresh,
            thresh_bin=b_i,
            default_left=def_left,
            left=self._build_depthwise(
                B_gpu, B_np, g_gpu, h_gpu, g_np, h_np, left_idx, edges, feats, depth + 1, left_hist, max_bins, use_gpu
            ),
            right=self._build_depthwise(
                B_gpu, B_np, g_gpu, h_gpu, g_np, h_np, right_idx, edges, feats, depth + 1, right_hist, max_bins, use_gpu
            ),
            gain=gain,
        )

    def _build_leafwise(
        self,
        B_gpu: Optional[vnp.ndarray],
        B_np: np.ndarray,
        g_gpu: Optional[vnp.ndarray],
        h_gpu: Optional[vnp.ndarray],
        g_np: np.ndarray,
        h_np: np.ndarray,
        idx: np.ndarray,
        edges: List[np.ndarray],
        feats: np.ndarray,
        root_hist: Tuple[np.ndarray, np.ndarray],
        max_bins: int,
        use_gpu: bool,
    ) -> _XGBNode:
        assert self.max_leaf_nodes is not None
        assert self.feature_importances_ is not None
        lam = self.reg_lambda
        seq = 0
        heap: list = []

        def _prep(
            node_idx: np.ndarray, depth: int, hist_pair: Optional[Tuple[np.ndarray, np.ndarray]]
        ) -> _XGBNode:
            nonlocal seq
            G_tot = float(np.sum(g_np[node_idx]))
            H_tot = float(np.sum(h_np[node_idx]))
            node = _XGBNode(weight=-G_tot / (H_tot + lam))
            if not self._can_split_node(node_idx, depth, H_tot) or hist_pair is None:
                return node
            gain, feat, b_i, thresh, def_left = self._best_split_from_hist(
                B_np, node_idx, hist_pair, feats, edges, max_bins, G_tot, H_tot
            )
            if feat == -1 or gain <= 1e-12:
                return node
            left_idx, right_idx = self._partition(B_np, node_idx, feat, b_i, def_left, max_bins)
            if len(left_idx) < self.min_samples_leaf or len(right_idx) < self.min_samples_leaf:
                return node
            seq += 1
            heapq.heappush(
                heap,
                (-gain, seq, node, node_idx, hist_pair, depth, (feat, b_i, thresh, def_left, left_idx, right_idx)),
            )
            return node

        root = _prep(idx, 0, root_hist)
        n_leaves = 1

        while heap and n_leaves < self.max_leaf_nodes:
            neg_gain, _, node, _, hist_pair, depth, split_info = heapq.heappop(heap)
            feat, b_i, thresh, def_left, left_idx, right_idx = split_info
            gain = -neg_gain

            node.feature = feat
            node.thresh_bin = b_i
            node.threshold = thresh
            node.default_left = def_left
            node.gain = gain
            self.feature_importances_[feat] += gain
            n_leaves += 1

            if n_leaves >= self.max_leaf_nodes:
                G_L, H_L = float(np.sum(g_np[left_idx])), float(np.sum(h_np[left_idx]))
                G_R, H_R = float(np.sum(g_np[right_idx])), float(np.sum(h_np[right_idx]))
                node.left = _XGBNode(weight=-G_L / (H_L + lam))
                node.right = _XGBNode(weight=-G_R / (H_R + lam))
                break

            can_l = depth + 1 < self.max_depth and len(left_idx) >= max(2, 2 * self.min_samples_leaf)
            can_r = depth + 1 < self.max_depth and len(right_idx) >= max(2, 2 * self.min_samples_leaf)

            if not can_l and not can_r:
                left_hist = right_hist = None
            elif len(left_idx) <= len(right_idx):
                small_hist = build_node_histograms(
                    B_gpu, B_np, g_gpu, h_gpu, g_np, h_np, left_idx, feats, max_bins, use_gpu=use_gpu
                )
                left_hist = small_hist if can_l else None
                right_hist = (
                    (hist_pair[0] - small_hist[0], np.maximum(hist_pair[1] - small_hist[1], 0.0))
                    if can_r
                    else None
                )
            else:
                small_hist = build_node_histograms(
                    B_gpu, B_np, g_gpu, h_gpu, g_np, h_np, right_idx, feats, max_bins, use_gpu=use_gpu
                )
                right_hist = small_hist if can_r else None
                left_hist = (
                    (hist_pair[0] - small_hist[0], np.maximum(hist_pair[1] - small_hist[1], 0.0))
                    if can_l
                    else None
                )

            node.left = _prep(left_idx, depth + 1, left_hist)
            node.right = _prep(right_idx, depth + 1, right_hist)

        return root

    def predict_binned(self, B_np: np.ndarray, max_bins: int) -> np.ndarray:
        assert self.root is not None
        out = np.empty(B_np.shape[0], dtype=np.float64)

        def _eval(node: _XGBNode, idx: np.ndarray) -> None:
            if len(idx) == 0:
                return
            if node.feature == -1:
                out[idx] = node.weight
                return
            bins_col = B_np[idx, node.feature]
            if node.default_left:
                go_left = (bins_col <= node.thresh_bin) | (bins_col == max_bins)
            else:
                go_left = bins_col <= node.thresh_bin
            _eval(node.left, idx[go_left])  # type: ignore[arg-type]
            _eval(node.right, idx[~go_left])  # type: ignore[arg-type]

        _eval(self.root, np.arange(B_np.shape[0], dtype=np.int32))
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.root is not None
        out = np.empty(X.shape[0], dtype=np.float64)

        def _eval(node: _XGBNode, idx: np.ndarray) -> None:
            if len(idx) == 0:
                return
            if node.feature == -1:
                out[idx] = node.weight
                return
            col = X[idx, node.feature]
            is_nan = np.isnan(col)
            go_left = (col <= node.threshold) | (is_nan if node.default_left else False)
            if not node.default_left:
                go_left = go_left & (~is_nan)
            _eval(node.left, idx[go_left])  # type: ignore[arg-type]
            _eval(node.right, idx[~go_left])  # type: ignore[arg-type]

        _eval(self.root, np.arange(X.shape[0], dtype=np.int32))
        return out


class XGBRegressor:
    """Vulkan-GPU Histogram Gradient Boosted Regressor (XGBoost & scikit-learn HGBDT API)."""

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: Optional[int] = 5,
        reg_lambda: float = 1.0,
        gamma: float = 0.0,
        min_child_weight: float = 1.0,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        max_bins: int = 64,
        random_state: Optional[int] = None,
        max_iter: Optional[int] = None,
        l2_regularization: Optional[float] = None,
        min_samples_leaf: int = 1,
        max_leaf_nodes: Optional[int] = None,
        early_stopping: bool = False,
        validation_fraction: float = 0.1,
        n_iter_no_change: int = 10,
        tol: float = 1e-7,
        use_gpu: bool = True,
    ) -> None:
        self.n_estimators = int(max_iter) if max_iter is not None else int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = None if max_depth is None else int(max_depth)
        self.reg_lambda = float(l2_regularization) if l2_regularization is not None else float(reg_lambda)
        self.gamma = float(gamma)
        self.min_child_weight = float(min_child_weight)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.max_bins = int(max_bins)
        self.random_state = random_state
        self.min_samples_leaf = max(1, int(min_samples_leaf))
        self.max_leaf_nodes = None if max_leaf_nodes is None else max(2, int(max_leaf_nodes))
        self.early_stopping = bool(early_stopping)
        self.validation_fraction = float(validation_fraction)
        self.n_iter_no_change = max(1, int(n_iter_no_change))
        self.tol = float(tol)
        self.use_gpu = bool(use_gpu)

        self.base_score_: float = 0.0
        self.n_iter_: int = 0
        self.trees_: List[_XGBTree] = []
        self.feature_importances_: Optional[vnp.ndarray] = None

    def fit(self, X: Any, y: Any) -> "XGBRegressor":
        X_np = to_gpu_2d(X).to_numpy().astype(np.float32)
        y_np = to_gpu_1d(y).to_numpy().astype(np.float64)
        n, d = X_np.shape
        rng = np.random.default_rng(self.random_state)

        use_es = self.early_stopping and n >= 20 and 0.0 < self.validation_fraction < 1.0
        if use_es:
            perm = rng.permutation(n).astype(np.int32)
            val_n = min(max(2, int(round(n * self.validation_fraction))), n - 4)
            val_idx = perm[:val_n]
            tr_idx = perm[val_n:]
        else:
            tr_idx = np.arange(n, dtype=np.int32)
            val_idx = np.empty(0, dtype=np.int32)

        edges = _xgb_bin_edges(X_np[tr_idx], self.max_bins)
        B_np = prebin_features(X_np, edges, self.max_bins)
        gpu_active = self.use_gpu and vnp.is_vulkan_available() and len(tr_idx) >= 256 and self.max_bins <= 256
        B_gpu = vnp.array(B_np, dtype=np.int32) if gpu_active else None

        self.base_score_ = float(np.mean(y_np[tr_idx]))
        pred = np.full(n, self.base_score_, dtype=np.float64)
        h_np = np.ones(n, dtype=np.float64)
        h_gpu = vnp.array(h_np.astype(np.float32), dtype=np.float32) if gpu_active else None
        sub_n = max(2, int(round(len(tr_idx) * self.subsample)))

        self.trees_ = []
        imp = np.zeros(d, dtype=np.float64)
        best_val = np.inf
        best_round = 0
        no_improve = 0

        for step in range(self.n_estimators):
            g_np = pred - y_np
            g_gpu = vnp.array(g_np.astype(np.float32), dtype=np.float32) if gpu_active else None
            idx = rng.choice(tr_idx, size=sub_n, replace=False).astype(np.int32) if self.subsample < 1.0 else tr_idx

            tree = _XGBTree(
                max_depth=self.max_depth,
                reg_lambda=self.reg_lambda,
                gamma=self.gamma,
                min_child_weight=self.min_child_weight,
                colsample_bytree=self.colsample_bytree,
                min_samples_leaf=self.min_samples_leaf,
                max_leaf_nodes=self.max_leaf_nodes,
                rng=rng,
            ).fit(B_gpu, B_np, g_gpu, h_gpu, g_np, h_np, idx, edges, self.max_bins, use_gpu=gpu_active)

            pred += self.learning_rate * tree.predict_binned(B_np, self.max_bins)
            self.trees_.append(tree)
            if tree.feature_importances_ is not None:
                imp += tree.feature_importances_

            if use_es:
                val_mse = float(np.mean((pred[val_idx] - y_np[val_idx]) ** 2))
                if val_mse < best_val - self.tol:
                    best_val = val_mse
                    best_round = step + 1
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= self.n_iter_no_change:
                        break

        if use_es and best_round > 0 and best_round < len(self.trees_):
            self.trees_ = self.trees_[:best_round]
        self.n_iter_ = len(self.trees_)

        tot = float(np.sum(imp))
        self.feature_importances_ = vnp.array((imp / tot if tot > 0 else imp).astype(np.float32))
        return self

    def predict(self, X: Any) -> vnp.ndarray:
        if not self.trees_:
            raise RuntimeError("XGBRegressor must be fitted before predict()")
        X_np = to_gpu_2d(X).to_numpy().astype(np.float32)
        pred = np.full(X_np.shape[0], self.base_score_, dtype=np.float64)
        for tree in self.trees_:
            pred += self.learning_rate * tree.predict(X_np)
        return vnp.array(pred.astype(np.float32))

    def score(self, X: Any, y: Any) -> float:
        return r2_score(y, self.predict(X))


class XGBClassifier:
    """Vulkan-GPU Histogram Gradient Boosted Classifier (XGBoost & scikit-learn HGBDT API)."""

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: Optional[int] = 5,
        reg_lambda: float = 1.0,
        gamma: float = 0.0,
        min_child_weight: float = 1.0,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        max_bins: int = 64,
        random_state: Optional[int] = None,
        max_iter: Optional[int] = None,
        l2_regularization: Optional[float] = None,
        min_samples_leaf: int = 1,
        max_leaf_nodes: Optional[int] = None,
        early_stopping: bool = False,
        validation_fraction: float = 0.1,
        n_iter_no_change: int = 10,
        tol: float = 1e-7,
        use_gpu: bool = True,
    ) -> None:
        self.n_estimators = int(max_iter) if max_iter is not None else int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = None if max_depth is None else int(max_depth)
        self.reg_lambda = float(l2_regularization) if l2_regularization is not None else float(reg_lambda)
        self.gamma = float(gamma)
        self.min_child_weight = float(min_child_weight)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.max_bins = int(max_bins)
        self.random_state = random_state
        self.min_samples_leaf = max(1, int(min_samples_leaf))
        self.max_leaf_nodes = None if max_leaf_nodes is None else max(2, int(max_leaf_nodes))
        self.early_stopping = bool(early_stopping)
        self.validation_fraction = float(validation_fraction)
        self.n_iter_no_change = max(1, int(n_iter_no_change))
        self.tol = float(tol)
        self.use_gpu = bool(use_gpu)

        self.classes_: Optional[np.ndarray] = None
        self.init_logits_: Optional[np.ndarray] = None
        self.n_iter_: int = 0
        self.trees_: List[List[_XGBTree]] = []
        self.feature_importances_: Optional[vnp.ndarray] = None

    def fit(self, X: Any, y: Any) -> "XGBClassifier":
        X_np = to_gpu_2d(X).to_numpy().astype(np.float32)
        y_raw = to_gpu_1d(y).to_numpy().astype(np.int32)
        classes, y_codes = np.unique(y_raw, return_inverse=True)
        self.classes_ = classes
        k = len(classes)
        n, d = X_np.shape
        rng = np.random.default_rng(self.random_state)

        use_es = self.early_stopping and n >= 20 and 0.0 < self.validation_fraction < 1.0
        if use_es:
            perm = rng.permutation(n).astype(np.int32)
            val_n = min(max(2, int(round(n * self.validation_fraction))), n - 4)
            val_idx = perm[:val_n]
            tr_idx = perm[val_n:]
        else:
            tr_idx = np.arange(n, dtype=np.int32)
            val_idx = np.empty(0, dtype=np.int32)

        edges = _xgb_bin_edges(X_np[tr_idx], self.max_bins)
        B_np = prebin_features(X_np, edges, self.max_bins)
        gpu_active = self.use_gpu and vnp.is_vulkan_available() and len(tr_idx) >= 256 and self.max_bins <= 256
        B_gpu = vnp.array(B_np, dtype=np.int32) if gpu_active else None

        priors = np.bincount(y_codes[tr_idx], minlength=k).astype(np.float64) / max(len(tr_idx), 1)
        self.init_logits_ = np.log(np.clip(priors, 1e-6, 1.0))
        logits = np.broadcast_to(self.init_logits_[None, :], (n, k)).copy()
        y_oh = np.eye(k, dtype=np.float64)[y_codes]
        sub_n = max(2, int(round(len(tr_idx) * self.subsample)))

        self.trees_ = []
        imp = np.zeros(d, dtype=np.float64)
        best_val = np.inf
        best_round = 0
        no_improve = 0

        for step in range(self.n_estimators):
            shifted = logits - np.max(logits, axis=1, keepdims=True)
            exp_s = np.exp(shifted)
            probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
            idx = rng.choice(tr_idx, size=sub_n, replace=False).astype(np.int32) if self.subsample < 1.0 else tr_idx

            step_trees: List[_XGBTree] = []
            for c in range(k):
                p_c = probs[:, c]
                g_c = p_c - y_oh[:, c]
                h_c = np.maximum(p_c * (1.0 - p_c), 1e-6)
                g_gpu = vnp.array(g_c.astype(np.float32), dtype=np.float32) if gpu_active else None
                h_gpu = vnp.array(h_c.astype(np.float32), dtype=np.float32) if gpu_active else None

                tree = _XGBTree(
                    max_depth=self.max_depth,
                    reg_lambda=self.reg_lambda,
                    gamma=self.gamma,
                    min_child_weight=self.min_child_weight,
                    colsample_bytree=self.colsample_bytree,
                    min_samples_leaf=self.min_samples_leaf,
                    max_leaf_nodes=self.max_leaf_nodes,
                    rng=rng,
                ).fit(B_gpu, B_np, g_gpu, h_gpu, g_c, h_c, idx, edges, self.max_bins, use_gpu=gpu_active)

                logits[:, c] += self.learning_rate * tree.predict_binned(B_np, self.max_bins)
                step_trees.append(tree)
                if tree.feature_importances_ is not None:
                    imp += tree.feature_importances_
            self.trees_.append(step_trees)

            if use_es:
                sh_v = logits[val_idx] - np.max(logits[val_idx], axis=1, keepdims=True)
                ex_v = np.exp(sh_v)
                pr_v = ex_v / np.sum(ex_v, axis=1, keepdims=True)
                val_ll = float(-np.mean(np.log(np.clip(pr_v[np.arange(len(val_idx)), y_codes[val_idx]], 1e-12, 1.0))))
                if val_ll < best_val - self.tol:
                    best_val = val_ll
                    best_round = step + 1
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= self.n_iter_no_change:
                        break

        if use_es and best_round > 0 and best_round < len(self.trees_):
            self.trees_ = self.trees_[:best_round]
        self.n_iter_ = len(self.trees_)

        tot = float(np.sum(imp))
        self.feature_importances_ = vnp.array((imp / tot if tot > 0 else imp).astype(np.float32))
        return self

    def predict_proba(self, X: Any) -> vnp.ndarray:
        if not self.trees_ or self.classes_ is None or self.init_logits_ is None:
            raise RuntimeError("XGBClassifier must be fitted before predict_proba()")
        X_np = to_gpu_2d(X).to_numpy().astype(np.float32)
        k = len(self.classes_)
        logits = np.broadcast_to(self.init_logits_[None, :], (X_np.shape[0], k)).copy()
        for step_trees in self.trees_:
            for c, tree in enumerate(step_trees):
                logits[:, c] += self.learning_rate * tree.predict(X_np)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_s = np.exp(shifted)
        probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
        return vnp.array(probs.astype(np.float32))

    def predict(self, X: Any) -> vnp.ndarray:
        assert self.classes_ is not None
        probs = self.predict_proba(X).to_numpy()
        return vnp.array(self.classes_[np.argmax(probs, axis=1)].astype(np.int32), dtype=np.int32)

    def score(self, X: Any, y: Any) -> float:
        return accuracy_score(y, self.predict(X))


HistGradientBoostingRegressor = XGBRegressor
HistGradientBoostingClassifier = XGBClassifier

__all__ = [
    "HistGradientBoostingClassifier",
    "HistGradientBoostingRegressor",
    "XGBClassifier",
    "XGBRegressor",
]
