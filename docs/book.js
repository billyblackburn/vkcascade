/* ==========================================================================
   vkdata Interactive Book — Shared Runtime Enhancements (docs/book.js)
   - Persisted 3-theme switcher (vivid / dark / light)
   - Reading scroll progress bar (compositor-only scaleX)
   - One-click Copy buttons on code blocks & API examples
   ========================================================================== */

(function initVkBook() {
  const THEME_KEY = 'vkbook_theme';
  const THEMES = [
    { id: 'vivid', label: 'Vulkan Vivid', short: 'Vivid', swatch: '#38bdf8' },
    { id: 'dark',  label: 'Antigravity Dark', short: 'Dark', swatch: '#8ab4f8' },
    { id: 'light', label: 'Editorial Light', short: 'Light', swatch: '#f59e0b' },
  ];

  function getSavedTheme() {
    try {
      const saved = localStorage.getItem(THEME_KEY);
      if (saved && THEMES.some((t) => t.id === saved)) return saved;
    } catch (_) {}
    return 'vivid';
  }

  function applyTheme(id) {
    const valid = THEMES.some((t) => t.id === id) ? id : 'vivid';
    document.documentElement.setAttribute('data-theme', valid);
    try {
      localStorage.setItem(THEME_KEY, valid);
    } catch (_) {}
    syncThemeControls(valid);
  }

  function syncThemeControls(activeId) {
    document.querySelectorAll('.vk-theme-btn[data-theme-choice]').forEach((btn) => {
      btn.setAttribute('aria-pressed', btn.dataset.themeChoice === activeId ? 'true' : 'false');
    });
    const current = THEMES.find((t) => t.id === activeId) || THEMES[0];
    document.querySelectorAll('.vk-theme-cycle').forEach((btn) => {
      btn.textContent = 'Theme: ' + current.short;
      btn.title = 'Switch theme (current: ' + current.label + ')';
    });
  }

  // Apply immediately to avoid flash
  applyTheme(getSavedTheme());

  document.addEventListener('DOMContentLoaded', () => {
    // 1. Wire any segmented theme switcher already in the page
    document.querySelectorAll('.vk-theme-btn[data-theme-choice]').forEach((btn) => {
      btn.addEventListener('click', () => applyTheme(btn.dataset.themeChoice));
    });

    // 2. Auto-inject compact Theme cycle button into chapter / subpage sticky navs
    const chapterNav = document.querySelector('.vkbook-nav');
    if (chapterNav && !chapterNav.querySelector('.vk-theme-cycle')) {
      const firstGroup = chapterNav.querySelector('span');
      if (firstGroup) {
        const cycleBtn = document.createElement('button');
        cycleBtn.type = 'button';
        cycleBtn.className = 'vk-theme-cycle';
        cycleBtn.addEventListener('click', () => {
          const cur = document.documentElement.getAttribute('data-theme') || 'vivid';
          const idx = THEMES.findIndex((t) => t.id === cur);
          const next = THEMES[(idx + 1) % THEMES.length];
          applyTheme(next.id);
        });
        firstGroup.appendChild(cycleBtn);
      }
    }

    // Also wire standalone cycle buttons (glossary / reference)
    document.querySelectorAll('.vk-theme-cycle').forEach((btn) => {
      if (btn.dataset.vkBound) return;
      btn.dataset.vkBound = '1';
      btn.addEventListener('click', () => {
        const cur = document.documentElement.getAttribute('data-theme') || 'vivid';
        const idx = THEMES.findIndex((t) => t.id === cur);
        const next = THEMES[(idx + 1) % THEMES.length];
        applyTheme(next.id);
      });
    });

    syncThemeControls(document.documentElement.getAttribute('data-theme') || 'vivid');

    // 3. Reading Progress Bar (chapters + long docs)
    if (document.body.classList.contains('jp-Notebook') || document.querySelector('.pkg-sec')) {
      let bar = document.getElementById('vk-read-progress');
      if (!bar) {
        bar = document.createElement('div');
        bar.id = 'vk-read-progress';
        bar.setAttribute('aria-hidden', 'true');
        document.body.prepend(bar);
      }
      let ticking = false;
      const updateProgress = () => {
        const doc = document.documentElement;
        const max = Math.max(1, doc.scrollHeight - window.innerHeight);
        const pct = Math.min(1, Math.max(0, window.scrollY / max));
        bar.style.transform = 'scaleX(' + pct.toFixed(4) + ')';
        ticking = false;
      };
      window.addEventListener(
        'scroll',
        () => {
          if (!ticking) {
            ticking = true;
            window.requestAnimationFrame(updateProgress);
          }
        },
        { passive: true },
      );
      updateProgress();
    }

    // 4. One-click Copy buttons on code snippets (.pkg-ex and chapter .jp-InputArea-editor)
    function attachCopyButton(container, getText) {
      if (!container || container.querySelector('.vk-copy-btn')) return;
      container.classList.add('vk-copy-wrap');
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'vk-copy-btn';
      btn.textContent = 'Copy';
      btn.setAttribute('aria-label', 'Copy code to clipboard');
      btn.addEventListener('click', async () => {
        const text = getText();
        try {
          await navigator.clipboard.writeText(text);
          btn.textContent = 'Copied';
          btn.classList.add('copied');
          setTimeout(() => {
            btn.textContent = 'Copy';
            btn.classList.remove('copied');
          }, 1500);
        } catch (_) {
          // Fallback selection copy
          const ta = document.createElement('textarea');
          ta.value = text;
          ta.style.position = 'fixed';
          ta.style.opacity = '0';
          document.body.appendChild(ta);
          ta.select();
          try {
            document.execCommand('copy');
            btn.textContent = 'Copied';
            btn.classList.add('copied');
            setTimeout(() => {
              btn.textContent = 'Copy';
              btn.classList.remove('copied');
            }, 1500);
          } catch (__) {}
          ta.remove();
        }
      });
      container.appendChild(btn);
    }

    document.querySelectorAll('pre.pkg-ex').forEach((pre) => {
      attachCopyButton(pre, () => (pre.querySelector('code') || pre).textContent.trim());
    });

    document.querySelectorAll('.jp-InputArea-editor').forEach((ed) => {
      const pre = ed.querySelector('pre');
      if (pre) attachCopyButton(ed, () => pre.textContent.trim());
    });
  });
})();
