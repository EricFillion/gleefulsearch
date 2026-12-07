document$.subscribe(() => {
  const home = document.querySelector(".md-header a.md-logo");
  const title = document.querySelector(".md-header__topic:first-child .md-ellipsis");
  if (home && title && !title.querySelector("a")) {
    const link = document.createElement("a");
    link.href = home.href;
    link.textContent = title.textContent.trim();
    title.replaceChildren(link);
  }
});
