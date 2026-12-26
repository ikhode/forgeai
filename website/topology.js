// A schematic of the example model. Each column represents a layer group.
export function drawTopology(svg) {
  const colors = ['#79e5ff', '#918eff', '#bc98ff', '#79e5ff'];
  const layers = [10, 8, 6, 3].map((size, layer) =>
    Array.from({ length: size }, (_, i) => ({
      x: 60 + 120 * layer,
      y: 146 + (i - (size - 1) / 2) * [24, 34, 37, 56][layer],
    }))
  );
  const edges = [];
  const nodes = [];
  layers.forEach((points, layer) => {
    points.forEach(({ x, y }, i) => {
      const color = colors[layer];
      layers[layer + 1]?.forEach((end, j) => {
        const active = (i * 7 + j * 3 + layer) % 11 === 0;
        edges.push(`<path d="M${x},${y} C${x + 56},${y} ${end.x - 56},${end.y} ${end.x},${end.y}"
          stroke="${color}" opacity="${active ? .88 : .17}" stroke-width="${active ? 1.8 : .85}" />`);
      });
      const r = layer === 0 ? 4 : layer === 3 ? 10 : 7;
      nodes.push(`<g transform="translate(${x} ${y})" fill="${color}">
        <circle r="${r * 2}" opacity=".09"/>
        <circle r="${r}" fill="#11182a" stroke="${color}" stroke-width="1.5"/>
        <circle r="${r * .48}"/>
      </g>`);
    });
  });
  svg.innerHTML = `<g fill="none">${edges.join('')}</g>${nodes.join('')}`;
}
