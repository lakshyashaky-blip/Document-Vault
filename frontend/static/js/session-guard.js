/**
 * Session guard for logged-in pages (library, document).
 * When the user comes back to a page with the Back/Forward button, the browser may restore it
 * from memory without running any code (so a logged-out user would still see their data).
 * On every back/forward arrival we hide the page, ask the server "am I still logged in?",
 * and send the user to the login page if not.
 */
(function () {
  function stillLoggedIn() {
    return fetch("/api/auth/me", { credentials: "include", cache: "no-store" })
      .then(function (r) {
        if (r.status === 401) { window.location.replace("/index.html"); return false; }
        return true;
      })
      .catch(function () { return true; }); // server unreachable: don't lock the page
  }

  window.addEventListener("pageshow", function (e) {
    var nav = performance.getEntriesByType && performance.getEntriesByType("navigation")[0];
    var fromHistory = e.persisted || (nav && nav.type === "back_forward");
    if (!fromHistory) return;
    document.documentElement.style.visibility = "hidden";
    stillLoggedIn().then(function (ok) {
      if (ok) document.documentElement.style.visibility = "";
    });
  });
})();
