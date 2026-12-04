const sectionLinks = [...document.querySelectorAll(".section-index a")];
const sections = sectionLinks.map(link => document.getElementById(link.hash.slice(1)));
const header = document.querySelector(".site-header");

function updateSection() {
  if (!sections.length || !header) return;
  const top = header.getBoundingClientRect().bottom + 48;
  let current = sections[0];
  for (const section of sections) {
    if (section.getBoundingClientRect().top <= top) current = section;
  }
  const documentBottom = document.documentElement.scrollHeight;
  if (window.scrollY + window.innerHeight >= documentBottom - 3) {
    current = sections[sections.length - 1];
  }
  for (const link of sectionLinks) {
    if (link.hash === "#" + current.id) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}

let scheduled = false;
window.addEventListener("scroll", () => {
  if (!scheduled) {
    scheduled = true;
    window.requestAnimationFrame(() => {
      updateSection();
      scheduled = false;
    });
  }
}, { passive: true });
updateSection();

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
      window.setTimeout(() => { copy.textContent = "Copy"; }, 1600);
    } catch {
      bibtex.focus();
      const range = document.createRange();
      range.selectNodeContents(bibtex);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      status.textContent = "BibTeX selected. Use your keyboard to copy.";
    }
  });
}
