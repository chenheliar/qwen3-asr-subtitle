// Apply the saved or system appearance before first paint.
(function () {
  try {
    var saved = localStorage.getItem("qwensub-theme");
    var dark = saved ? saved === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    document.documentElement.classList.toggle("dark", dark);
  } catch (_) {
    document.documentElement.dataset.theme = "light";
  }
})();
