for (const grid of document.querySelectorAll(".patch-grid")) {
  const view = Number(grid.dataset.view);
  for (let index = 0; index < 256; index += 1) {
    const row = Math.floor(index / 16);
    const col = index % 16;
    const tile = Math.floor(row / 4) * 4 + Math.floor(col / 4);
    const withinTile = (row % 4) * 4 + (col % 4);
    const firstWide = (tile * 7 + view * 3) % 16;

    const patch = document.createElement("span");
    if (withinTile === firstWide || withinTile === (firstWide + 9) % 16) {
      patch.className = "wide";
    }
    grid.append(patch);
  }
}

const copy = document.querySelector("#copy-citation");
const bibtex = document.querySelector("#bibtex");
const status = document.querySelector("#copy-status");

if (navigator.clipboard && copy && bibtex && status) {
  copy.hidden = false;
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(bibtex.innerText.trim());
      copy.textContent = "Copied";
      status.textContent = "BibTeX copied to clipboard.";
      window.setTimeout(() => { copy.textContent = "Copy BibTeX"; }, 1600);
    } catch {
      const range = document.createRange();
      range.selectNodeContents(bibtex);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      bibtex.focus();
      status.textContent = "BibTeX selected. Use your keyboard to copy.";
    }
  });
}
