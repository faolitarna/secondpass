(async () => {
  const specs = JSON.parse(document.getElementById("chart-specs").textContent);
  const scatter = [];
  for (const [name, spec] of Object.entries(specs)) {
    const {view} = await vegaEmbed("#chart-" + name, spec, {
      actions: false, renderer: "svg"
    });
    if (name === "cost" || name === "latency") scatter.push(view);
  }

  function highlight(method) {
    for (const view of scatter) view.signal("highlight", method).runAsync();
  }
  for (const view of scatter) {
    view.addEventListener("mouseover", (_, item) => {
      if (item?.datum?.method) highlight(item.datum.method);
    });
    view.addEventListener("mouseout", () => highlight(""));
  }
})();
