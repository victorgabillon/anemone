/* Progressive enhancement: code remains selectable without JavaScript. */
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("figure").forEach((figure) => {
    if (figure.scrollWidth > figure.clientWidth) {
      figure.tabIndex = 0;
      figure.setAttribute("role", "group");
      figure.setAttribute("aria-label", "Scrollable diagram; use left and right arrow keys");
    }
  });
  if (!navigator.clipboard) return;
  document.querySelectorAll("div.highlight > pre").forEach((pre) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "copy-code";
    button.textContent = "Copy";
    button.setAttribute("aria-label", "Copy code to clipboard");
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(pre.textContent);
        button.textContent = "Copied";
        setTimeout(() => { button.textContent = "Copy"; }, 1500);
      } catch { button.textContent = "Select to copy"; }
    });
    pre.before(button);
  });
});
