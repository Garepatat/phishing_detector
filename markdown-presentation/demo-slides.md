---
marp: true
theme: learning-group
---

# Marp Demo

This is a demo of Marp, a Markdown presentation tool.

![RAAIT_logo](./images/RAAIT_logo.svg)

---

## Features

- Easy to use
- Supports Markdown syntax
- Customizable themes
- Export to PDF and HTML
- Live preview

---

## Example: math in Marp

$$ e^{i\pi} + 1 = 0 $$

---


## Example: Mermaid in Marp

<script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
<script>
  mermaid.initialize({ startOnLoad: true });
</script>

```mermaid
graph TD;
    A-->B;
    A-->C;
    B-->D;
    C-->D;
```

---

## Example: iframe in Marp (ml5)

<iframe src="https://editor.p5js.org/ml5/full/eGHBdmCLe"></iframe>

---

## Example: p5 in Marp

<div id=p5-canvas></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/p5.js/1.4.0/p5.min.js"></script>

<script>
  function setup() {
    createCanvas(400, 400).parent('p5-canvas');
  }

  function draw() {
    background(220);
    fill(255, 0, 0);
    circle(mouseX, mouseY, 50, 50);
  }
</script>

---

## Example: d3 in Marp

<div id=d3-canvas></div>

<script src="https://d3js.org/d3.v7.min.js"></script>

<script>
  const data = [10, 20, 30, 40, 50];
  
  const svg = d3.select('#d3-canvas')
    .append('svg')
    .attr('width', 400)
    .attr('height', 400);
  
  svg.selectAll('circle')
    .data(data)
    .enter()
    .append('circle')
    .attr('cx', (d, i) => (i + 1) * 70)
    .attr('cy', 200)
    .attr('r', d => d / 2)
    .attr('fill', 'steelblue');
</script>