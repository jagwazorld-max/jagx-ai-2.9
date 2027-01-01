// JagX AI 2.9 Pro — Interactive 2D Autonomous Driving Simulation Lab
// STRICTLY EDUCATIONAL / SIMULATION ONLY — NOT CERTIFIED OR SAFE FOR REAL VEHICLES!

export function mountDrivingSim(container) {
  container.innerHTML = `
    <div class="sim-shell">
      <div class="sim-banner">
        <strong>⚠ SIMULATION ONLY — NOT FOR REAL VEHICLES</strong>
        <span>Educational 2D sandbox demonstrating 7-ray simulated LiDAR, PID lane keeping, traffic-light perception, obstacle lane-change planning &amp; AEB braking. Not ISO 26262 certified.</span>
      </div>
      <div class="sim-controls">
        <button class="btn-primary" id="simPlayBtn">⏸ Pause</button>
        <button class="btn-secondary" data-scen="highway">Highway Cruise</button>
        <button class="btn-secondary" data-scen="obstacle">Obstacle Avoid</button>
        <button class="btn-secondary" data-scen="light">Traffic Light</button>
        <button class="btn-secondary" data-scen="aeb">Emergency Stop</button>
        <label class="temp-ctrl"><span>Target</span><input type="range" id="simSpeed" min="30" max="120" value="72" /><b id="simSpeedLbl">72 km/h</b></label>
        <button class="btn-secondary" id="simSpawnBtn">+ Spawn Obstacle</button>
      </div>
      <div class="sim-stage">
        <canvas id="simCanvas" width="840" height="320"></canvas>
        <div class="sim-hud">
          <div class="metric-tile"><div class="metric-val" id="hudSpeed">0</div><div class="metric-lbl">Speed (km/h)</div></div>
          <div class="metric-tile"><div class="metric-val" id="hudLane">Lane 2</div><div class="metric-lbl">Target Lane</div></div>
          <div class="metric-tile"><div class="metric-val" id="hudSteer">0.0°</div><div class="metric-lbl">PID Steer</div></div>
          <div class="metric-tile"><div class="metric-val" id="hudState">CRUISE</div><div class="metric-lbl">Planner State</div></div>
          <div class="metric-tile"><div class="metric-val" id="hudDist">—</div><div class="metric-lbl">Front LiDAR (m)</div></div>
          <div class="metric-tile"><div class="metric-val" id="hudBrake">0%</div><div class="metric-lbl">AEB / Brake</div></div>
        </div>
      </div>
    </div>
  `;

  const canvas = container.querySelector("#simCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const roadTop = 76, roadBot = 244, laneH = (roadBot - roadTop) / 3;
  const laneCenter = (idx) => roadTop + laneH * (idx + 0.5);

  let running = true;
  let scenario = "obstacle";
  let targetKmh = 72;
  let car = { x: 150, y: laneCenter(1), vx: 18, steer: 0, targetLane: 1, laneOffset: 0, brake: 0, state: "CRUISE" };
  let pidInt = 0, pidPrev = 0;
  let roadScroll = 0;
  let obstacles = [];
  let light = { active: false, x: 560, phase: "GREEN", timer: 0 };
  let rays = [];

  function resetScenario(sc) {
    scenario = sc;
    car = { x: 150, y: laneCenter(1), vx: targetKmh / 3.6, steer: 0, targetLane: 1, laneOffset: 0, brake: 0, state: "CRUISE" };
    pidInt = 0; pidPrev = 0;
    obstacles = [];
    light = { active: false, x: 580, phase: "GREEN", timer: 0 };
    if (sc === "obstacle") {
      obstacles.push({ x: 540, lane: 1, w: 54, h: 28, speed: 6, color: "#f59e0b" });
      obstacles.push({ x: 820, lane: 0, w: 54, h: 28, speed: 8, color: "#a855f7" });
    } else if (sc === "light") {
      light = { active: true, x: 600, phase: "RED", timer: 0 };
    } else if (sc === "aeb") {
      obstacles.push({ x: 460, lane: 0, w: 54, h: 28, speed: 0, color: "#ef4444" });
      obstacles.push({ x: 460, lane: 1, w: 54, h: 28, speed: 0, color: "#ef4444" });
      obstacles.push({ x: 460, lane: 2, w: 54, h: 28, speed: 0, color: "#ef4444" });
    } else {
      obstacles.push({ x: 760, lane: 2, w: 52, h: 28, speed: 12, color: "#38bdf8" });
    }
  }

  function castRay(ang) {
    const maxD = 240;
    const dx = Math.cos(ang), dy = Math.sin(ang);
    let best = maxD;
    let hit = false;
    for (let d = 16; d <= maxD; d += 6) {
      const rx = car.x + 26 + dx * d;
      const ry = car.y + dy * d;
      if (ry < roadTop || ry > roadBot) { best = d; hit = true; break; }
      for (const o of obstacles) {
        const oy = laneCenter(o.lane);
        if (rx >= o.x - o.w / 2 && rx <= o.x + o.w / 2 && ry >= oy - o.h / 2 && ry <= oy + o.h / 2) {
          best = d; hit = true; break;
        }
      }
      if (hit) break;
    }
    return { ang, d: best, hit };
  }

  function laneClear(laneIdx, minAhead = 220, minBehind = 30) {
    for (const o of obstacles) {
      if (o.lane !== laneIdx) continue;
      const dist = o.x - car.x;
      if (dist > -minBehind && dist < minAhead) return false;
    }
    return true;
  }

  function step(dt) {
    if (!running) return;
    const targetV = targetKmh / 3.6;

    // 1. Traffic light cycle
    if (light.active) {
      light.timer += dt;
      if (light.phase === "RED" && light.timer > 3.6) { light.phase = "GREEN"; light.timer = 0; }
      else if (light.phase === "GREEN" && light.timer > 4.0) { light.phase = "YELLOW"; light.timer = 0; }
      else if (light.phase === "YELLOW" && light.timer > 1.5) { light.phase = "RED"; light.timer = 0; }
    }

    // 2. Simulated 7-ray LiDAR
    const rayAngles = [-0.65, -0.38, -0.16, 0, 0.16, 0.38, 0.65];
    rays = rayAngles.map(castRay);
    const frontDistPx = rays[3].d;
    const frontMeters = (frontDistPx / 9).toFixed(1);

    // 3. Planner (Lane change + Traffic light + AEB)
    let wantV = targetV;
    car.brake = 0;
    car.state = "CRUISE";
    const obsAhead = obstacles
      .filter((o) => o.lane === car.targetLane && o.x > car.x)
      .sort((a, b) => a.x - b.x)[0];

    if (obsAhead && obsAhead.x - car.x < 210) {
      const cands = [car.targetLane - 1, car.targetLane + 1].filter((l) => l >= 0 && l <= 2);
      const safe = cands.find((l) => laneClear(l, 220, 40));
      if (safe !== undefined) {
        car.targetLane = safe;
        car.state = "LANE CHANGE";
      } else if (obsAhead.x - car.x < 105) {
        wantV = 0;
        car.brake = 100;
        car.state = "AEB STOP";
      } else {
        wantV = Math.min(wantV, obsAhead.speed * 0.85);
        car.brake = 45;
        car.state = "FOLLOW";
      }
    }

    if (light.active && (light.phase === "RED" || light.phase === "YELLOW")) {
      const dStop = light.x - (car.x + 28);
      if (dStop > -10 && dStop < 190) {
        wantV = dStop < 55 ? 0 : Math.min(wantV, Math.max(0, (dStop - 30) * 0.16));
        car.brake = dStop < 55 ? 95 : 55;
        car.state = light.phase === "RED" ? "STOP LIGHT" : "YIELD";
      }
    }

    // 4. Longitudinal speed update
    const acc = wantV < car.vx ? -9.5 : 4.2;
    if (Math.abs(wantV - car.vx) < 0.25) car.vx = wantV;
    else car.vx = Math.max(0, Math.min(40, car.vx + Math.sign(wantV - car.vx) * Math.abs(acc) * dt));

    // 5. Lateral PID lane-keeping controller
    const targetY = laneCenter(car.targetLane);
    const err = targetY - car.y;
    pidInt = Math.max(-120, Math.min(120, pidInt + err * dt));
    const deriv = (err - pidPrev) / Math.max(0.001, dt);
    pidPrev = err;
    const u = 0.045 * err + 0.002 * pidInt + 0.018 * deriv;
    car.steer = Math.max(-0.42, Math.min(0.42, u));
    car.y += car.steer * Math.max(4, car.vx) * 6.5 * dt;
    car.y = Math.max(roadTop + 18, Math.min(roadBot - 18, car.y));

    // 6. Scroll world & obstacles
    roadScroll = (roadScroll + car.vx * 9 * dt) % 80;
    for (const o of obstacles) {
      o.x -= (car.vx - o.speed) * 9 * dt;
      if (o.x < -80 && scenario !== "aeb") {
        o.x = W + 80 + Math.random() * 240;
        o.lane = Math.floor(Math.random() * 3);
      }
    }

    // Update HUD
    container.querySelector("#hudSpeed").textContent = Math.round(car.vx * 3.6);
    container.querySelector("#hudLane").textContent = `Lane ${car.targetLane + 1}`;
    container.querySelector("#hudSteer").textContent = `${(car.steer * 57.3).toFixed(1)}°`;
    container.querySelector("#hudState").textContent = car.state;
    container.querySelector("#hudState").style.color = car.state.includes("AEB") || car.state.includes("STOP") ? "#f87171" : car.state.includes("CHANGE") ? "#fbbf24" : "#22d3ee";
    container.querySelector("#hudDist").textContent = rays[3].hit ? `${frontMeters}m` : ">26m";
    container.querySelector("#hudBrake").textContent = `${car.brake}%`;
  }

  function draw() {
    ctx.fillStyle = "#060b14";
    ctx.fillRect(0, 0, W, H);
    // Shoulders
    ctx.fillStyle = "#0b1a1e";
    ctx.fillRect(0, 0, W, roadTop);
    ctx.fillRect(0, roadBot, W, H - roadBot);
    // Asphalt
    ctx.fillStyle = "#111827";
    ctx.fillRect(0, roadTop, W, roadBot - roadTop);
    // Road borders
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(0, roadTop); ctx.lineTo(W, roadTop); ctx.moveTo(0, roadBot); ctx.lineTo(W, roadBot); ctx.stroke();
    // Dashed lane markers
    ctx.strokeStyle = "#475569"; ctx.lineWidth = 2; ctx.setLineDash([28, 28]);
    ctx.lineDashOffset = roadScroll;
    for (let l = 1; l <= 2; l++) {
      const ly = roadTop + l * laneH;
      ctx.beginPath(); ctx.moveTo(0, ly); ctx.lineTo(W, ly); ctx.stroke();
    }
    ctx.setLineDash([]);

    // Planned target lane highlight
    ctx.fillStyle = "rgba(34, 211, 238, 0.06)";
    ctx.fillRect(car.x + 25, roadTop + car.targetLane * laneH, 240, laneH);

    // Traffic light stop bar + signal
    if (light.active) {
      ctx.strokeStyle = "#f8fafc"; ctx.lineWidth = 4;
      ctx.beginPath(); ctx.moveTo(light.x, roadTop); ctx.lineTo(light.x, roadBot); ctx.stroke();
      ctx.fillStyle = "#1e293b"; ctx.fillRect(light.x - 10, 14, 20, 52);
      const colMap = { RED: "#ef4444", YELLOW: "#f59e0b", GREEN: "#10b981" };
      ["RED", "YELLOW", "GREEN"].forEach((ph, idx) => {
        ctx.fillStyle = light.phase === ph ? colMap[ph] : "#0f172a";
        ctx.beginPath(); ctx.arc(light.x, 25 + idx * 15, 5, 0, Math.PI * 2); ctx.fill();
      });
    }

    // LiDAR rays
    for (const r of rays) {
      const ex = car.x + 26 + Math.cos(r.ang) * r.d;
      const ey = car.y + Math.sin(r.ang) * r.d;
      ctx.strokeStyle = r.hit ? "rgba(248, 113, 113, 0.65)" : "rgba(34, 211, 238, 0.25)";
      ctx.lineWidth = r.hit ? 1.8 : 1;
      ctx.beginPath(); ctx.moveTo(car.x + 26, car.y); ctx.lineTo(ex, ey); ctx.stroke();
      if (r.hit) {
        ctx.fillStyle = "#f87171"; ctx.beginPath(); ctx.arc(ex, ey, 3.2, 0, Math.PI * 2); ctx.fill();
      }
    }

    // Obstacles
    for (const o of obstacles) {
      const oy = laneCenter(o.lane);
      ctx.fillStyle = o.color;
      ctx.beginPath(); ctx.roundRect(o.x - o.w / 2, oy - o.h / 2, o.w, o.h, 6); ctx.fill();
      ctx.fillStyle = "#060a12"; ctx.font = "bold 9px ui-monospace"; ctx.textAlign = "center";
      ctx.fillText("OBS", o.x, oy + 3);
    }

    // Ego vehicle (JagX Test Car)
    ctx.save();
    ctx.translate(car.x, car.y);
    ctx.rotate(car.steer * 0.65);
    ctx.fillStyle = "#22d3ee";
    ctx.beginPath(); ctx.roundRect(-28, -15, 56, 30, 8); ctx.fill();
    ctx.fillStyle = "#082f49";
    ctx.beginPath(); ctx.roundRect(-8, -11, 24, 22, 4); ctx.fill();
    if (car.brake > 20) {
      ctx.fillStyle = "#ef4444";
      ctx.fillRect(-30, -12, 4, 8); ctx.fillRect(-30, 4, 4, 8);
    }
    ctx.restore();

    ctx.fillStyle = "#94a3b8"; ctx.font = "11px ui-monospace"; ctx.textAlign = "left";
    ctx.fillText(`SCENARIO: ${scenario.toUpperCase()}  |  7-RAY LIDAR  |  PID LANE-KEEP  |  SIMULATION ONLY`, 16, H - 14);
  }

  let last = performance.now();
  function loop(now) {
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    step(dt);
    draw();
    if (document.body.contains(canvas)) requestAnimationFrame(loop);
  }

  container.querySelector("#simPlayBtn").onclick = (e) => {
    running = !running;
    e.target.textContent = running ? "⏸ Pause" : "▶ Resume";
  };
  container.querySelectorAll("[data-scen]").forEach((b) => b.onclick = () => resetScenario(b.dataset.scen));
  container.querySelector("#simSpeed").oninput = (e) => {
    targetKmh = Number(e.target.value);
    container.querySelector("#simSpeedLbl").textContent = `${targetKmh} km/h`;
  };
  container.querySelector("#simSpawnBtn").onclick = () => {
    obstacles.push({ x: W - 40, lane: car.targetLane, w: 54, h: 28, speed: 4, color: "#fb7185" });
  };

  resetScenario("obstacle");
  requestAnimationFrame(loop);
}
