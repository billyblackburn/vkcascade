/* ==========================================================================
   vkcascade Interactive Book — Shared Runtime Enhancements (docs/book.js)
   - Vulkan Vivid theme
   - Reading scroll progress bar (compositor-only scaleX)
   - One-click Copy buttons on code blocks & API examples
   ========================================================================== */

(function initVkBook() {
  document.documentElement.setAttribute('data-theme', 'vivid');

  document.addEventListener('DOMContentLoaded', () => {
    // 1. Reading Progress Bar (chapters + long docs)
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
