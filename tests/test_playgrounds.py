"""Targeted tests for vkdashboards.playgrounds HTML5 Canvas widgets."""

import vkdashboards as vkp


def test_interact_perceptron_html():
    w = vkp.interact_perceptron(dataset="XOR")
    html = w._repr_html_()
    assert "<canvas" in html
    assert "<script>" in html
    assert '"XOR"' in html
    assert "Auto-Train" in html


def test_interact_mlp_html():
    w = vkp.interact_mlp(dataset="Spiral", hidden=8, activation="relu")
    html = w._repr_html_()
    assert "<canvas" in html
    assert "<script>" in html
    assert '"Spiral"' in html
    assert '"relu"' in html


def test_interact_conv2d_html():
    w = vkp.interact_conv2d(preset="shirt", kernel="vert")
    html = w._repr_html_()
    assert "<canvas" in html
    assert "<script>" in html
    assert '"shirt"' in html
    assert '"vert"' in html
    assert "Apply ReLU" in html


def test_interact_attention_html():
    w = vkp.interact_attention(preset="england", causal=True)
    html = w._repr_html_()
    assert "<canvas" in html
    assert "<script>" in html
    assert '"england"' in html
    assert "Causal Mask" in html
    assert '"" +' not in html
    assert "roundRect" not in html


def test_domain_playgrounds_render_valid_html():
    import vkdashboards as vkpn

    widgets = [
        vkpn.interact_regression(),
        vkpn.interact_cosine_search(),
        vkpn.interact_timeseries(),
        vkpn.interact_gcn(),
        vkpn.interact_dna_motif(),
        vkpn.interact_pointcloud(),
    ]
    for w in widgets:
        h = w._repr_html_()
        assert "<canvas" in h and "<script>" in h
        assert '"" +' not in h
        assert "ctx.roundRect" not in h
