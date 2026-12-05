/* LotteryGPT Console · 文档页交互 (后端已渲染 markdown)
   - 平滑滚动 + ScrollSpy 高亮当前 section
   - 代码块 hover 复制按钮
   - 顶部 quick-jump pill 跳转
*/
(function () {
  const body = document.getElementById("docs-body");
  if (!body) return;

  // 1. 给代码块加复制按钮
  body.querySelectorAll("pre.doc-code, pre").forEach((pre) => {
    if (pre.querySelector(".docs-copy")) return;
    const code = pre.querySelector("code");
    if (!code) return;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "docs-copy";
    btn.title = "复制代码";
    btn.innerHTML = '<i class="ph ph-copy"></i>';
    btn.addEventListener("click", () => {
      navigator.clipboard.writeText(code.textContent || "").then(() => {
        btn.innerHTML = '<i class="ph ph-check"></i>';
        setTimeout(() => (btn.innerHTML = '<i class="ph ph-copy"></i>'), 1500);
      });
    });
    pre.appendChild(btn);
  });

  // 2. 平滑滚动(顶栏 sticky 高度补偿)
  function smoothScroll(e) {
    const a = e.currentTarget;
    const href = a.getAttribute("href");
    if (!href || !href.startsWith("#")) return;
    const target = document.getElementById(href.slice(1));
    if (!target) return;
    e.preventDefault();
    const top = target.getBoundingClientRect().top + window.pageYOffset - 80;
    window.scrollTo({ top, behavior: "smooth" });
    history.replaceState(null, "", href);
  }

  document.querySelectorAll(".quickjump-pill, .docs-toc-list a, .doc-anchor").forEach((a) => {
    a.addEventListener("click", smoothScroll);
  });

  // 3. ScrollSpy: 高亮当前 section
  const tocNav = document.getElementById("docs-toc-nav");
  if (tocNav) {
    const sections = Array.from(body.querySelectorAll("h2[id], h1[id]"));
    const links = Array.from(tocNav.querySelectorAll("a"));
    const linkMap = new Map();
    links.forEach((a) => {
      const href = a.getAttribute("href");
      if (href && href.startsWith("#")) linkMap.set(href.slice(1), a);
    });

    function onScroll() {
      const fromTop = window.pageYOffset + 120;
      let current = null;
      for (const s of sections) {
        if (s.offsetTop <= fromTop) current = s.id;
      }
      links.forEach((a) => a.classList.remove("is-active"));
      if (current && linkMap.has(current)) {
        const activeLink = linkMap.get(current);
        activeLink.classList.add("is-active");
        // 让活跃链接保持在可视范围
        const navRect = tocNav.getBoundingClientRect();
        const linkRect = activeLink.getBoundingClientRect();
        if (linkRect.top < navRect.top || linkRect.bottom > navRect.bottom) {
          activeLink.scrollIntoView({ block: "nearest", behavior: "smooth" });
        }
      }
    }
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }
})();
