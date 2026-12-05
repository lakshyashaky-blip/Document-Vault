/**
 * Theme + motion helpers for The Vault.
 * Load in <head> (no defer) so the saved theme is applied before first paint.
 *  - Light is the default; the choice is remembered in localStorage.
 *  - Injects a sun/moon toggle button (masthead, landing nav, or floating on the login page).
 *  - Scroll-reveal for elements with the .reveal class, and nav shadow on scroll.
 */
(function () {
  var KEY = "vault-theme";
  var root = document.documentElement;
  root.classList.add("js");

  function read() {
    try { var v = localStorage.getItem(KEY); if (v === "light" || v === "dark") return v; } catch (e) {}
    return "light";
  }
  function current() { return root.getAttribute("data-theme") === "dark" ? "dark" : "light"; }

  function apply(theme) {
    root.setAttribute("data-theme", theme);
    var meta = document.querySelector('meta[name="theme-color"]');
    if (!meta) { meta = document.createElement("meta"); meta.name = "theme-color"; document.head.appendChild(meta); }
    meta.content = theme === "dark" ? "#12151c" : "#faf6ec";
    var btn = document.querySelector(".theme-toggle");
    if (btn) {
      var label = theme === "dark" ? "Switch to light mode" : "Switch to dark mode";
      btn.setAttribute("aria-label", label);
      btn.setAttribute("title", label);
    }
  }

  apply(read()); // before first paint

  var SUN = '<svg class="icon-sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>';
  var MOON = '<svg class="icon-moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>';

  function toggle() {
    root.classList.add("theme-anim");
    var next = current() === "dark" ? "light" : "dark";
    apply(next);
    try { localStorage.setItem(KEY, next); } catch (e) {}
    setTimeout(function () { root.classList.remove("theme-anim"); }, 500);
  }

  function mountToggle() {
    var btn = document.createElement("button");
    btn.type = "button";
    btn.className = "theme-toggle";
    btn.innerHTML = SUN + MOON;
    btn.addEventListener("click", toggle);

    var userTag = document.querySelector(".user-tag");
    var navActions = document.querySelector(".landing-nav-actions");
    if (userTag) userTag.insertBefore(btn, userTag.querySelector("button"));
    else if (navActions) navActions.insertBefore(btn, navActions.firstChild);
    else { btn.classList.add("floating"); document.body.appendChild(btn); }
    apply(current());
  }

  function setupReveal() {
    var items = document.querySelectorAll(".reveal");
    if (!items.length) return;
    if (!("IntersectionObserver" in window)) { items.forEach(function (el) { el.classList.add("in"); }); return; }
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } });
    }, { threshold: 0.15, rootMargin: "0px 0px -40px 0px" });
    items.forEach(function (el) { io.observe(el); });
  }

  function setupNavShadow() {
    var nav = document.querySelector(".landing-nav");
    if (!nav) return;
    var on = function () { nav.classList.toggle("scrolled", window.scrollY > 8); };
    window.addEventListener("scroll", on, { passive: true });
    on();
  }

  // keep several open tabs in sync
  window.addEventListener("storage", function (e) { if (e.key === KEY && (e.newValue === "light" || e.newValue === "dark")) apply(e.newValue); });

  function ready() { mountToggle(); setupReveal(); setupNavShadow(); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", ready);
  else ready();
})();
