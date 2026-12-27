/* Progressive enhancement: code remains selectable without JavaScript. */
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".search-demo").forEach((demo) => {
    const controls = demo.querySelector(".demo-controls");
    const states = demo.querySelectorAll(".demo-state");
    const reveal = controls.querySelector("[data-reveal]");
    const buttons = controls.querySelectorAll("button[data-budget]");
    const show = (budget, announce) => {
      states.forEach((state) => { state.hidden = state.dataset.budget !== budget; });
      buttons.forEach((button) => {
        button.setAttribute("aria-pressed", String(button.dataset.budget === budget));
      });
      if (reveal) {
        reveal.textContent = budget === "2" ? "Reveal the four final scores" : "Back to the estimates";
      }
      if (announce) {
        const state = demo.querySelector(`.demo-state[data-budget="${budget}"]`);
        demo.querySelector(".demo-status").textContent = state.querySelector(".demo-explanation").textContent;
      }
    };
    buttons.forEach((button) => button.addEventListener("click", () => show(button.dataset.budget, true)));
    if (reveal) {
      reveal.addEventListener("click", () => show(states[0].hidden ? "2" : "6", true));
    }
    show(states[0].dataset.budget, false);
    controls.hidden = false;
  });
  if (!navigator.clipboard) return;
  document.querySelectorAll("div.highlight > pre").forEach((pre) => {
    // Reference signatures, contextual excerpts and expected output are selectable,
    // but only commands and explicitly complete programs get an execution copy aid.
    if (pre.closest(".code-fragment") || !pre.closest(".highlight-bash, .highlight-sh, .highlight-shell, .copyable")) return;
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
