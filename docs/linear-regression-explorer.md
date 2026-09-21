<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Linear Regression Explorer</title>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/p5.js/1.9.0/p5.min.js"></script>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

    * { margin: 0; padding: 0; box-sizing: border-box; }

    body {
      background: #ffffff;
      color: #1a1a2e;
      font-family: 'IBM Plex Sans', sans-serif;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      min-height: 100vh;
      padding: 24px;
      gap: 0;
    }

    h1 {
      font-family: 'IBM Plex Mono', monospace;
      font-weight: 600;
      font-size: 1.1rem;
      letter-spacing: 0.15em;
      text-transform: uppercase;
      color: #1a5fa8;
      margin-bottom: 6px;
    }

    .subtitle {
      font-size: 0.78rem;
      color: #6a7080;
      letter-spacing: 0.05em;
      margin-bottom: 18px;
      font-family: 'IBM Plex Mono', monospace;
    }

    #canvas-container canvas {
      border-radius: 6px 6px 0 0;
      display: block;
    }

    #controls {
      width: 800px;
      background: #f2f2fa;
      border: 1px solid #c8cce0;
      border-top: none;
      border-radius: 0 0 6px 6px;
      display: flex;
      align-items: center;
      gap: 14px;
      padding: 10px 18px;
    }

    .ctrl-btn {
      font-family: 'IBM Plex Mono', monospace;
      font-size: 0.7rem;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      background: #e8eaf6;
      color: #1a5fa8;
      border: 1px solid #b8c0d8;
      border-radius: 4px;
      padding: 6px 13px;
      cursor: pointer;
      transition: background 0.12s, border-color 0.12s;
      display: flex;
      align-items: center;
      gap: 6px;
      white-space: nowrap;
      user-select: none;
    }
    .ctrl-btn:disabled { color: #b0b8d0; border-color: #dde0ee; cursor: not-allowed; }
    .ctrl-btn:not(:disabled):hover { background: #d8e0f5; border-color: #5a80c0; }
    .ctrl-btn:not(:disabled):active { background: #c8d5f0; }
    .ctrl-btn.active { background: #c0d5ff; border-color: #3a70b0; color: #1a5fa8; }
    .ctrl-btn svg { width: 11px; height: 11px; fill: currentColor; flex-shrink: 0; }

    .sep { width: 1px; height: 26px; background: #c8cce0; flex-shrink: 0; }

    .slider-group {
      display: flex;
      align-items: center;
      gap: 10px;
      flex: 1;
    }

    .slider-label {
      font-family: 'IBM Plex Mono', monospace;
      font-size: 0.7rem;
      color: #9099b0;
      white-space: nowrap;
      transition: color 0.15s;
    }
    .slider-label.on { color: #3a6090; }

    input[type=range] {
      -webkit-appearance: none;
      appearance: none;
      height: 3px;
      background: #c0c8e0;
      border-radius: 2px;
      outline: none;
      flex: 1;
      cursor: pointer;
    }
    input[type=range]:disabled { opacity: 0.25; cursor: not-allowed; }
    input[type=range]::-webkit-slider-thumb {
      -webkit-appearance: none;
      width: 13px; height: 13px;
      border-radius: 50%;
      background: #4a80c0;
      cursor: pointer;
    }
    input[type=range]:disabled::-webkit-slider-thumb { background: #b0b8d0; }

    #alpha-val {
      font-family: 'IBM Plex Mono', monospace;
      font-size: 0.7rem;
      color: #1a5fa8;
      min-width: 52px;
      text-align: right;
    }

    .info-row {
      display: flex;
      gap: 22px;
      margin-top: 12px;
      font-family: 'IBM Plex Mono', monospace;
      font-size: 0.7rem;
      color: #6a7080;
    }
    .info-row span { color: #2a6090; }
  </style>
</head>
<body>
  <h1>Linear Regression Explorer</h1>
  <p class="subtitle">Left: click to add/remove points · Right: click or drag to place (w, b)</p>
  <div id="canvas-container"></div>

  <div id="controls">
    <button class="ctrl-btn" id="play-btn" disabled>
      <svg viewBox="0 0 10 10"><polygon points="1,0 9,5 1,10"/></svg>Play
    </button>
    <button class="ctrl-btn" id="step-btn" disabled>
      <svg viewBox="0 0 10 10"><polygon points="0,0 6,5 0,10"/><rect x="7.5" y="0" width="2.5" height="10"/></svg>Step
    </button>
    <button class="ctrl-btn" id="reset-btn" disabled>
      <svg viewBox="0 0 12 12"><path d="M6,1 A5,5 0 1,1 1,6 M1,1 L1,6 L6,6" stroke="currentColor" stroke-width="1.6" fill="none" stroke-linejoin="round" stroke-linecap="round"/></svg>Reset
    </button>

    <div class="sep"></div>

    <div class="slider-group">
      <span class="slider-label" id="alpha-label">α (lr)</span>
      <input type="range" id="alpha-slider" min="-4" max="0" step="0.05" value="-2" disabled>
      <span id="alpha-val">1.00e-2</span>
    </div>
  </div>

  <div class="info-row">
    <div>Cost J: <span id="cost-display">—</span></div>
    <div>w: <span id="w-display">—</span></div>
    <div>b: <span id="b-display">—</span></div>
    <div>Steps: <span id="steps-display">0</span></div>
  </div>

<script>
// ─── Shared state exposed to outer scope ───────────────────────────────────────
let gdPlaying = false;
let playInterval = null;

new p5(function(p) {
  const W = 800, H = 400, PAD = 44, MID = W/2;
  const LEFT_W = MID, RIGHT_W = MID;
  const wMin = -3, wMax = 3, bMin = -2, bMax = 2;
  const GRID = 80, HIT = 10;

  let dataPoints = [];
  let selW = 0.5, selB = 0.5, hasSelection = false;
  let isDraggingRight = false;
  let costGrid, minCost = 0, maxCost = 1, costDirty = true;
  let leftBuf, rightBuf, costImg;
  let gdTrace = [];   // [{w01,b01}]
  let gdSteps = 0;

  // ── coords ────────────────────────────────────────────────────────────────
  function d2l(dx,dy){ return {x:PAD+dx*(LEFT_W-2*PAD), y:H-PAD-dy*(H-2*PAD)}; }
  function l2d(px,py){ return {x:(px-PAD)/(LEFT_W-2*PAD), y:1-(py-PAD)/(H-2*PAD)}; }
  function p2r(w01,b01){ return {x:PAD+w01*(RIGHT_W-2*PAD), y:H-PAD-b01*(H-2*PAD)}; }
  function r2p(px,py){ return {w:(px-PAD)/(RIGHT_W-2*PAD), b:1-(py-PAD)/(H-2*PAD)}; }
  function inRight(mx,my){ let lx=mx-MID; return mx>=MID&&lx>=PAD&&lx<=RIGHT_W-PAD&&my>=PAD&&my<=H-PAD; }
  function nearPt(mx,my){
    let best=-1, bd=HIT;
    for(let i=0;i<dataPoints.length;i++){
      let pp=d2l(dataPoints[i].x,dataPoints[i].y);
      let d=Math.hypot(pp.x-mx,pp.y-my);
      if(d<bd){bd=d;best=i;}
    }
    return best;
  }

  // ── math ──────────────────────────────────────────────────────────────────
  function cost(w,b){
    if(!dataPoints.length) return 0;
    let s=0;
    for(let pt of dataPoints){let ax=pt.x*6-3,ay=pt.y*4-2,e=w*ax+b-ay;s+=e*e;}
    return s/dataPoints.length;
  }
  function grad(w,b){
    if(!dataPoints.length) return {dw:0,db:0};
    let dw=0,db=0,n=dataPoints.length;
    for(let pt of dataPoints){let ax=pt.x*6-3,ay=pt.y*4-2,e=w*ax+b-ay;dw+=e*ax;db+=e;}
    return {dw:2*dw/n,db:2*db/n};
  }
  function getAlpha(){ return Math.pow(10,parseFloat(document.getElementById('alpha-slider').value)); }

  function doStep(){
    if(!hasSelection||!dataPoints.length) return;
    let a=getAlpha();
    let w=wMin+selW*(wMax-wMin), b=bMin+selB*(bMax-bMin);
    let {dw,db}=grad(w,b);
    let nw=w-a*dw, nb=b-a*db;
    selW=p.constrain((nw-wMin)/(wMax-wMin),0,1);
    selB=p.constrain((nb-bMin)/(bMax-bMin),0,1);
    gdTrace.push({w01:selW,b01:selB});
    gdSteps++;
    updateInfo();
  }

  // ── cost image ────────────────────────────────────────────────────────────
  function rebuildCost(){
    costGrid=new Float32Array(GRID*GRID);
    let mn=Infinity,mx2=-Infinity;
    for(let wi=0;wi<GRID;wi++) for(let bi=0;bi<GRID;bi++){
      let c=cost(wMin+(wi/(GRID-1))*(wMax-wMin), bMin+(bi/(GRID-1))*(bMax-bMin));
      costGrid[bi*GRID+wi]=c;
      if(c<mn)mn=c; if(c>mx2)mx2=c;
    }
    minCost=mn; maxCost=mx2===mn?mn+1:mx2; costDirty=false;
    costImg.loadPixels();
    for(let wi=0;wi<GRID;wi++) for(let bi=0;bi<GRID;bi++){
      let t=Math.sqrt((costGrid[bi*GRID+wi]-minCost)/(maxCost-minCost));
      let r,g,b;
      if(t<0.33){let s=t/0.33;r=p.lerp(10,30,s);g=p.lerp(20,160,s);b=p.lerp(60,180,s);}
      else if(t<0.66){let s=(t-0.33)/0.33;r=p.lerp(30,240,s);g=p.lerp(160,210,s);b=p.lerp(180,30,s);}
      else{let s=(t-0.66)/0.34;r=p.lerp(240,255,s);g=p.lerp(210,255,s);b=p.lerp(30,255,s);}
      let idx=((GRID-1-bi)*GRID+wi)*4;
      costImg.pixels[idx]=r;costImg.pixels[idx+1]=g;costImg.pixels[idx+2]=b;costImg.pixels[idx+3]=255;
    }
    costImg.updatePixels();
  }

  // ── draw left ─────────────────────────────────────────────────────────────
  function drawLeft(){
    let g=leftBuf; g.clear(); g.background(248,248,255);
    g.stroke(210,215,235); g.strokeWeight(1);
    for(let i=0;i<=4;i++){
      g.line(PAD+i*(LEFT_W-2*PAD)/4,PAD,PAD+i*(LEFT_W-2*PAD)/4,H-PAD);
      g.line(PAD,PAD+i*(H-2*PAD)/4,LEFT_W-PAD,PAD+i*(H-2*PAD)/4);
    }
    let ax0=d2l(0,0);
    g.stroke(100,120,180); g.strokeWeight(1.5);
    g.line(PAD,ax0.y,LEFT_W-PAD,ax0.y); g.line(ax0.x,PAD,ax0.x,H-PAD);
    g.noStroke(); g.fill(80,100,155); g.textFont('IBM Plex Mono'); g.textSize(9);
    g.textAlign(g.CENTER); g.text('DATA SPACE',LEFT_W/2,14);
    g.textAlign(g.LEFT);   g.text('y',PAD-16,ax0.y+4);
    g.textAlign(g.CENTER); g.text('x',ax0.x,H-PAD+14);

    if(hasSelection){
      let w=wMin+selW*(wMax-wMin), b=bMin+selB*(bMax-bMin);
      let p0=d2l(0,(w*(-3)+b+2)/4), p1=d2l(1,(w*3+b+2)/4);
      g.stroke(120,200,120,200); g.strokeWeight(2);
      g.drawingContext.save();
      g.drawingContext.rect(PAD,PAD,LEFT_W-2*PAD,H-2*PAD);
      g.drawingContext.clip();
      g.line(p0.x,p0.y,p1.x,p1.y);
      g.drawingContext.restore();
      for(let pt of dataPoints){
        let ax=pt.x*6-3,ay=pt.y*4-2,pred=(w*ax+b+2)/4;
        let pp=d2l(pt.x,pt.y),pp2=d2l(pt.x,pred);
        g.stroke(255,100,80,100); g.strokeWeight(1); g.line(pp.x,pp.y,pp2.x,pp2.y);
      }
    }

    let hi=nearPt(p.mouseX,p.mouseY);
    for(let i=0;i<dataPoints.length;i++){
      let pt=dataPoints[i], pp=d2l(pt.x,pt.y);
      if(i===hi){ g.noFill(); g.stroke(255,80,80,220); g.strokeWeight(1.5); g.ellipse(pp.x,pp.y,16,16); }
      g.fill(i===hi?255:120, i===hi?100:180, i===hi?100:255);
      g.noStroke(); g.ellipse(pp.x,pp.y,8,8);
      g.fill(200,230,255); g.ellipse(pp.x,pp.y,3,3);
    }
    g.noFill(); g.stroke(180,190,220); g.strokeWeight(1); g.rect(0,0,LEFT_W-1,H-1);
    g.stroke(160,180,230); g.strokeWeight(2); g.line(LEFT_W-1,0,LEFT_W-1,H);
  }

  // ── draw right ────────────────────────────────────────────────────────────
  function drawRight(){
    let g=rightBuf; g.clear(); g.background(248,248,255);
    let mW=RIGHT_W-2*PAD, mH=H-2*PAD;
    if(!dataPoints.length){
      g.fill(100,120,170); g.noStroke(); g.textFont('IBM Plex Mono'); g.textSize(11);
      g.textAlign(g.CENTER,g.CENTER); g.text('Add data points\nto see cost landscape',RIGHT_W/2,H/2);
      g.noFill(); g.stroke(180,190,220); g.strokeWeight(1); g.rect(0,0,RIGHT_W-1,H-1);
      return;
    }
    g.image(costImg,PAD,PAD,mW,mH);
    g.stroke(0,0,0,30); g.strokeWeight(0.5);
    for(let i=0;i<=6;i++){
      g.line(PAD+i*mW/6,PAD,PAD+i*mW/6,H-PAD);
      g.line(PAD,PAD+i*mH/6,RIGHT_W-PAD,PAD+i*mH/6);
    }
    let w0px=PAD+(0-wMin)/(wMax-wMin)*mW, b0py=H-PAD-(0-bMin)/(bMax-bMin)*mH;
    g.stroke(30,50,120,120); g.strokeWeight(1);
    g.line(w0px,PAD,w0px,H-PAD); g.line(PAD,b0py,RIGHT_W-PAD,b0py);

    // Trace
    if(gdTrace.length>1){
      for(let i=1;i<gdTrace.length;i++){
        let frac=i/(gdTrace.length-1);
        let a0=p2r(gdTrace[i-1].w01,gdTrace[i-1].b01);
        let a1=p2r(gdTrace[i].w01,gdTrace[i].b01);
        // Color fades from dim purple to bright violet
        g.stroke(
          p.lerp(100,210,frac),
          p.lerp(60,80,frac),
          p.lerp(180,255,frac),
          p.lerp(80,230,frac)
        );
        g.strokeWeight(1.5); g.line(a0.x,a0.y,a1.x,a1.y);
      }
      for(let i=1;i<gdTrace.length;i++){
        let frac=i/(gdTrace.length-1);
        let pp=p2r(gdTrace[i].w01,gdTrace[i].b01);
        g.fill(p.lerp(120,220,frac), p.lerp(70,90,frac), p.lerp(200,255,frac), p.lerp(80,200,frac));
        g.noStroke(); g.ellipse(pp.x,pp.y,3,3);
      }
    }

    // Selection dot
    if(hasSelection){
      let pp=p2r(selW,selB);
      let ring=isDraggingRight?22:16;
      g.noFill(); g.stroke(255,255,255,isDraggingRight?240:180);
      g.strokeWeight(isDraggingRight?2:1.5); g.ellipse(pp.x,pp.y,ring,ring);
      g.fill(255,255,255); g.noStroke();
      g.ellipse(pp.x,pp.y,isDraggingRight?7:5,isDraggingRight?7:5);
      let w=wMin+selW*(wMax-wMin),b=bMin+selB*(bMax-bMin);
      g.fill(20,60,140); g.noStroke(); g.textFont('IBM Plex Mono'); g.textSize(9); g.textAlign(g.LEFT);
      let tx=pp.x+10,ty=pp.y-10;
      if(tx+80>RIGHT_W-PAD) tx=pp.x-90;
      g.text(`w=${w.toFixed(2)}`,tx,ty); g.text(`b=${b.toFixed(2)}`,tx,ty+12);
    }

    // Labels
    g.fill(60,80,140); g.noStroke(); g.textFont('IBM Plex Mono'); g.textSize(9);
    g.textAlign(g.CENTER); g.text('COST LANDSCAPE  J(w,b)',RIGHT_W/2,14);
    g.text('w  →',RIGHT_W-PAD/2,H-PAD+14);
    g.textAlign(g.RIGHT); g.text('b',PAD-6,PAD+4);
    g.textSize(8); g.fill(100,120,170);
    g.textAlign(g.CENTER);
    for(let i=0;i<=3;i++) g.text((wMin+i*(wMax-wMin)/3).toFixed(1),PAD+(i/3)*mW,H-PAD+10);
    g.textAlign(g.RIGHT);
    for(let i=0;i<=3;i++) g.text((bMin+i*(bMax-bMin)/3).toFixed(1),PAD-4,H-PAD-(i/3)*mH+3);
    g.noFill(); g.stroke(180,190,220); g.strokeWeight(1); g.rect(0,0,RIGHT_W-1,H-1);
  }

  // ── info ──────────────────────────────────────────────────────────────────
  function updateInfo(){
    if(hasSelection&&dataPoints.length){
      let w=wMin+selW*(wMax-wMin),b=bMin+selB*(bMax-bMin);
      document.getElementById('cost-display').textContent=cost(w,b).toFixed(5);
      document.getElementById('w-display').textContent=w.toFixed(4);
      document.getElementById('b-display').textContent=b.toFixed(4);
    } else {
      document.getElementById('cost-display').textContent='—';
      document.getElementById('w-display').textContent='—';
      document.getElementById('b-display').textContent='—';
    }
    document.getElementById('steps-display').textContent=gdSteps;
    updateCtrl();
  }

  function updateCtrl(){
    let on=hasSelection&&dataPoints.length>0;
    document.getElementById('play-btn').disabled=!on;
    document.getElementById('step-btn').disabled=!on;
    document.getElementById('reset-btn').disabled=!on;
    document.getElementById('alpha-slider').disabled=!on;
    document.getElementById('alpha-label').className='slider-label'+(on?' on':'');
  }

  // ── selection helper ──────────────────────────────────────────────────────
  function pickRight(mx,my){
    let lx=mx-MID, param=r2p(lx,my);
    selW=p.constrain(param.w,0,1); selB=p.constrain(param.b,0,1);
    hasSelection=true;
    gdTrace=[{w01:selW,b01:selB}]; gdSteps=0;
    stopPlay(); updateInfo();
  }

  // ── p5 setup/draw ─────────────────────────────────────────────────────────
  p.setup=function(){
    let cnv=p.createCanvas(W,H); cnv.parent('canvas-container');
    leftBuf=p.createGraphics(LEFT_W,H); rightBuf=p.createGraphics(RIGHT_W,H);
    costImg=p.createImage(GRID,GRID); p.colorMode(p.RGB);
  };

  p.draw=function(){
    p.background(255,255,255);
    if(costDirty&&dataPoints.length) rebuildCost();
    drawLeft(); drawRight();
    p.image(leftBuf,0,0); p.image(rightBuf,MID,0);
    if(isDraggingRight||inRight(p.mouseX,p.mouseY)) p.cursor('crosshair');
    else if(nearPt(p.mouseX,p.mouseY)!==-1) p.cursor('pointer');
    else if(p.mouseX>=PAD&&p.mouseX<=LEFT_W-PAD&&p.mouseY>=PAD&&p.mouseY<=H-PAD) p.cursor('cell');
    else p.cursor(p.ARROW);
  };

  p.mousePressed=function(){
    let mx=p.mouseX,my=p.mouseY;
    if(mx>=0&&mx<LEFT_W&&my>=0&&my<H){
      if(mx>=PAD&&mx<=LEFT_W-PAD&&my>=PAD&&my<=H-PAD){
        let idx=nearPt(mx,my);
        if(idx!==-1){
          dataPoints.splice(idx,1); costDirty=true;
          if(!dataPoints.length){hasSelection=false;stopPlay();}
        } else {
          let d=l2d(mx,my);
          if(d.x>=0&&d.x<=1&&d.y>=0&&d.y<=1){dataPoints.push(d);costDirty=true;}
        }
        gdTrace=hasSelection?[{w01:selW,b01:selB}]:[];
        gdSteps=0; updateInfo();
      }
    } else if(inRight(mx,my)){ isDraggingRight=true; pickRight(mx,my); }
  };

  p.mouseDragged=function(){
    if(isDraggingRight){
      let lx=p.constrain(p.mouseX-MID,PAD,RIGHT_W-PAD);
      let cy=p.constrain(p.mouseY,PAD,H-PAD);
      let param=r2p(lx,cy);
      selW=p.constrain(param.w,0,1); selB=p.constrain(param.b,0,1);
      hasSelection=true; gdTrace=[{w01:selW,b01:selB}]; gdSteps=0;
      stopPlay(); updateInfo();
    }
  };

  p.mouseReleased=function(){ isDraggingRight=false; };

  p.doubleClicked=function(){
    if(p.mouseX>=0&&p.mouseX<LEFT_W){
      dataPoints=[];hasSelection=false;costDirty=true;
      gdTrace=[];gdSteps=0;stopPlay();updateInfo();
    }
  };

  // ── expose to outer scope ─────────────────────────────────────────────────
  window._gdStep=function(){ doStep(); };
  window._gdReset=function(){
    gdTrace=hasSelection?[{w01:selW,b01:selB}]:[];
    gdSteps=0; updateInfo();
  };
});

// ─── Outer controls ───────────────────────────────────────────────────────────
function stopPlay(){
  gdPlaying=false;
  clearInterval(playInterval); playInterval=null;
  let btn=document.getElementById('play-btn');
  btn.classList.remove('active');
  btn.innerHTML='<svg viewBox="0 0 10 10"><polygon points="1,0 9,5 1,10"/></svg>Play';
}

function startPlay(){
  gdPlaying=true;
  let btn=document.getElementById('play-btn');
  btn.classList.add('active');
  btn.innerHTML='<svg viewBox="0 0 10 10"><rect x="1" y="0" width="3" height="10"/><rect x="6" y="0" width="3" height="10"/></svg>Pause';
  playInterval=setInterval(function(){
    window._gdStep&&window._gdStep();
  }, 50);
}

document.getElementById('play-btn').addEventListener('click',function(){
  if(gdPlaying) stopPlay(); else startPlay();
});
document.getElementById('step-btn').addEventListener('click',function(){
  stopPlay(); window._gdStep&&window._gdStep();
});
document.getElementById('reset-btn').addEventListener('click',function(){
  stopPlay(); window._gdReset&&window._gdReset();
});

// Alpha slider display
const alphaSlider=document.getElementById('alpha-slider');
const alphaVal=document.getElementById('alpha-val');
function fmtAlpha(){ alphaVal.textContent=Math.pow(10,parseFloat(alphaSlider.value)).toExponential(2); }
alphaSlider.addEventListener('input',fmtAlpha);
fmtAlpha();
</script>
</body>
</html>