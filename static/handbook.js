(() => {
  const root = document.documentElement;
  const themeBtn = document.getElementById("theme-toggle");
  const savedTheme = localStorage.getItem("ai-handbook-theme");
  if (savedTheme === "dark" || savedTheme === "light") {
    root.setAttribute("data-theme", savedTheme);
  }

  function updateThemeLabel() {
    if (!themeBtn) return;
    const isDark = root.getAttribute("data-theme") === "dark";
    themeBtn.textContent = isDark ? "☀ 浅色模式" : "☾ 深色模式";
  }
  updateThemeLabel();

  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      localStorage.setItem("ai-handbook-theme", next);
      updateThemeLabel();
    });
  }

  // Reading progress bar
  const progressBar = document.getElementById("reading-progress-bar");
  function updateProgress() {
    if (!progressBar) return;
    const docH = document.documentElement.scrollHeight - window.innerHeight;
    const pct = docH > 0 ? Math.min(100, Math.max(0, (window.scrollY / docH) * 100)) : 0;
    progressBar.style.width = `${pct.toFixed(1)}%`;
  }
  window.addEventListener("scroll", updateProgress, { passive: true });
  updateProgress();

  // Mobile sidebar drawer
  const sidebar = document.getElementById("sidebar");
  const backdrop = document.getElementById("sidebar-backdrop");
  const menuBtn = document.getElementById("mobile-menu-btn");

  function setDrawer(open) {
    if (!sidebar || !backdrop) return;
    sidebar.classList.toggle("open", open);
    backdrop.classList.toggle("open", open);
  }

  if (menuBtn) {
    menuBtn.addEventListener("click", () => setDrawer(!sidebar.classList.contains("open")));
  }
  if (backdrop) {
    backdrop.addEventListener("click", () => setDrawer(false));
  }
  document.querySelectorAll(".toc-nav a").forEach((a) => {
    a.addEventListener("click", () => {
      if (window.innerWidth <= 960) setDrawer(false);
    });
  });

  // TOC active state on scroll
  const sections = Array.from(document.querySelectorAll(".chapter-section[id]"));
  const tocLinks = Array.from(document.querySelectorAll(".toc-link[href^='#']"));
  if (sections.length && tocLinks.length && "IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            const id = entry.target.getAttribute("id");
            tocLinks.forEach((link) => {
              link.classList.toggle("active", link.getAttribute("href") === `#${id}`);
            });
          }
        });
      },
      { rootMargin: "-18% 0px -68% 0px", threshold: 0 }
    );
    sections.forEach((sec) => observer.observe(sec));
  }

  // Sidebar quick filter
  const searchInput = document.getElementById("toc-filter");
  if (searchInput) {
    searchInput.addEventListener("input", () => {
      const q = searchInput.value.trim().toLowerCase();
      document.querySelectorAll(".toc-group").forEach((group) => {
        const text = group.textContent.toLowerCase();
        group.style.display = !q || text.includes(q) ? "" : "none";
      });
    });
  }
})();
