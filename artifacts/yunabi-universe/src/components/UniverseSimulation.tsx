import { useRef, useEffect, useState, useCallback } from "react";

const GRID_SIZE = 50;
const ALPHA = 0.15;
const BETA = 0.05;
const GAMMA = 0.2;
const OMEGA_FEEDBACK = 0.15;
const OMEGA_DECAY = 0.97;

type Mode = "inject" | "stabilize" | "chaos";

interface Stats {
  step: number;
  totalEnergy: number;
  avgField: number;
  maxVal: number;
  minVal: number;
  positivePct: number;
  omegaEnergy: number;
}

function phiRule(val: number): number {
  return Math.tanh(val) + 0.3 * Math.sin(val);
}

function randn(): number {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function createGrid(size: number, fill: () => number): Float32Array {
  const arr = new Float32Array(size * size);
  for (let i = 0; i < arr.length; i++) arr[i] = fill();
  return arr;
}

function rollRow(grid: Float32Array, size: number, shift: number): Float32Array {
  const out = new Float32Array(size * size);
  for (let r = 0; r < size; r++) {
    const srcRow = ((r - shift) % size + size) % size;
    for (let c = 0; c < size; c++) {
      out[r * size + c] = grid[srcRow * size + c];
    }
  }
  return out;
}

function rollCol(grid: Float32Array, size: number, shift: number): Float32Array {
  const out = new Float32Array(size * size);
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      const srcCol = ((c - shift) % size + size) % size;
      out[r * size + c] = grid[r * size + srcCol];
    }
  }
  return out;
}

function updateGrid(
  grid: Float32Array,
  omega: Float32Array,
  size: number
): [Float32Array, Float32Array] {
  const newGrid = new Float32Array(size * size);
  const newOmega = new Float32Array(size * size);

  for (let i = 0; i < size * size; i++) {
    const phi = phiRule(grid[i]);
    const noise = BETA * randn();
    newGrid[i] = grid[i] + ALPHA * phi + noise;
    newOmega[i] = OMEGA_DECAY * omega[i] + (1 - OMEGA_DECAY) * newGrid[i];
    newGrid[i] += OMEGA_FEEDBACK * newOmega[i];
  }

  const up = rollRow(newGrid, size, 1);
  const down = rollRow(newGrid, size, -1);
  const left = rollCol(newGrid, size, 1);
  const right = rollCol(newGrid, size, -1);

  const result = new Float32Array(size * size);
  for (let i = 0; i < size * size; i++) {
    const smooth = (up[i] + down[i] + left[i] + right[i]) / 4;
    const raw = (1 - GAMMA) * newGrid[i] + GAMMA * smooth;
    result[i] = Math.max(-20, Math.min(20, raw));
  }

  return [result, newOmega];
}

function computeStats(grid: Float32Array, omega: Float32Array, step: number): Stats {
  const n = grid.length;
  let sum = 0, sumAbs = 0, max = -Infinity, min = Infinity, pos = 0, omegaSum = 0;
  for (let i = 0; i < n; i++) {
    const v = grid[i];
    sum += v;
    sumAbs += Math.abs(v);
    if (v > max) max = v;
    if (v < min) min = v;
    if (v > 0) pos++;
    omegaSum += Math.abs(omega[i]);
  }
  return {
    step,
    totalEnergy: sumAbs,
    avgField: sum / n,
    maxVal: max,
    minVal: min,
    positivePct: (pos / n) * 100,
    omegaEnergy: omegaSum,
  };
}

function StatBox({ label, value, color }: { label: string; value: string; color?: string }) {
  return (
    <div className="flex flex-col items-center bg-gray-900 border border-gray-800 rounded px-3 py-2 min-w-0">
      <span className={`text-sm font-mono font-semibold ${color ?? "text-gray-100"}`}>{value}</span>
      <span className="text-xs text-gray-500 mt-0.5 text-center leading-tight">{label}</span>
    </div>
  );
}

export default function UniverseSimulation() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const gridRef = useRef<Float32Array>(createGrid(GRID_SIZE, randn));
  const omegaRef = useRef<Float32Array>(new Float32Array(GRID_SIZE * GRID_SIZE));
  const modeRef = useRef<Mode>("inject");
  const mouseDownRef = useRef(false);
  const mousePosRef = useRef({ x: -1, y: -1 });
  const animFrameRef = useRef<number>(0);
  const stepRef = useRef(0);
  const [mode, setMode] = useState<Mode>("inject");
  const [running, setRunning] = useState(true);
  const runningRef = useRef(true);
  const [stats, setStats] = useState<Stats>({
    step: 0, totalEnergy: 0, avgField: 0, maxVal: 0, minVal: 0, positivePct: 50, omegaEnergy: 0,
  });

  const changeMode = useCallback((m: Mode) => {
    modeRef.current = m;
    setMode(m);
  }, []);

  const drawGrid = useCallback((canvas: HTMLCanvasElement) => {
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const grid = gridRef.current;
    const size = GRID_SIZE;
    const cellW = canvas.width / size;
    const cellH = canvas.height / size;

    const imageData = ctx.createImageData(canvas.width, canvas.height);
    const data = imageData.data;

    for (let r = 0; r < size; r++) {
      for (let c = 0; c < size; c++) {
        const val = grid[r * size + c];
        const intensity = Math.min(255, Math.floor(Math.abs(val) * 80));
        const px = Math.floor(c * cellW);
        const py = Math.floor(r * cellH);
        const pw = Math.ceil(cellW);
        const ph = Math.ceil(cellH);

        let red = 30, green = 30, blue = 30;
        if (val > 0) {
          red = intensity;
          green = 50;
          blue = 50;
        } else {
          red = 50;
          green = 50;
          blue = intensity;
        }

        for (let dy = 0; dy < ph && py + dy < canvas.height; dy++) {
          for (let dx = 0; dx < pw && px + dx < canvas.width; dx++) {
            const idx = ((py + dy) * canvas.width + (px + dx)) * 4;
            data[idx] = red;
            data[idx + 1] = green;
            data[idx + 2] = blue;
            data[idx + 3] = 255;
          }
        }
      }
    }

    ctx.putImageData(imageData, 0, 0);
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const loop = () => {
      if (!runningRef.current) {
        animFrameRef.current = requestAnimationFrame(loop);
        return;
      }

      if (mouseDownRef.current) {
        const { x, y } = mousePosRef.current;
        if (x >= 0 && x < GRID_SIZE && y >= 0 && y < GRID_SIZE) {
          const idx = y * GRID_SIZE + x;
          if (modeRef.current === "inject") {
            gridRef.current[idx] += 2.0;
          } else if (modeRef.current === "stabilize") {
            gridRef.current[idx] = Math.sign(gridRef.current[idx]) * 0.1;
            omegaRef.current[idx] *= 0.2;
          } else if (modeRef.current === "chaos") {
            gridRef.current[idx] += (Math.random() * 6) - 3;
          }
        }
      }

      const [newGrid, newOmega] = updateGrid(gridRef.current, omegaRef.current, GRID_SIZE);
      gridRef.current = newGrid;
      omegaRef.current = newOmega;
      stepRef.current += 1;

      drawGrid(canvas);

      if (stepRef.current % 6 === 0) {
        setStats(computeStats(gridRef.current, omegaRef.current, stepRef.current));
      }

      animFrameRef.current = requestAnimationFrame(loop);
    };

    animFrameRef.current = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(animFrameRef.current);
  }, [drawGrid]);

  const getGridPos = useCallback((canvas: HTMLCanvasElement, clientX: number, clientY: number) => {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const canvasX = (clientX - rect.left) * scaleX;
    const canvasY = (clientY - rect.top) * scaleY;
    return {
      x: Math.floor((canvasX / canvas.width) * GRID_SIZE),
      y: Math.floor((canvasY / canvas.height) * GRID_SIZE),
    };
  }, []);

  const handleMouseMove = useCallback((e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    mousePosRef.current = getGridPos(canvas, e.clientX, e.clientY);
  }, [getGridPos]);

  const handleTouchMove = useCallback((e: React.TouchEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const canvas = canvasRef.current;
    if (!canvas || e.touches.length === 0) return;
    const touch = e.touches[0];
    mousePosRef.current = getGridPos(canvas, touch.clientX, touch.clientY);
  }, [getGridPos]);

  const handleReset = useCallback(() => {
    gridRef.current = createGrid(GRID_SIZE, randn);
    omegaRef.current = new Float32Array(GRID_SIZE * GRID_SIZE);
    stepRef.current = 0;
    setStats({ step: 0, totalEnergy: 0, avgField: 0, maxVal: 0, minVal: 0, positivePct: 50, omegaEnergy: 0 });
  }, []);

  const togglePause = useCallback(() => {
    runningRef.current = !runningRef.current;
    setRunning(r => !r);
  }, []);

  const modeConfig: { mode: Mode; label: string; key: string; color: string; description: string }[] = [
    { mode: "inject", label: "Inject", key: "1", color: "bg-red-700 hover:bg-red-600", description: "Add energy to the field" },
    { mode: "stabilize", label: "Stabilize", key: "2", color: "bg-blue-700 hover:bg-blue-600", description: "Collapse local state" },
    { mode: "chaos", label: "Chaos", key: "3", color: "bg-purple-700 hover:bg-purple-600", description: "Inject random noise" },
  ];

  useEffect(() => {
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "1") changeMode("inject");
      if (e.key === "2") changeMode("stabilize");
      if (e.key === "3") changeMode("chaos");
      if (e.key === " ") togglePause();
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [changeMode, togglePause]);

  const avgColor = stats.avgField > 0.2 ? "text-red-400" : stats.avgField < -0.2 ? "text-blue-400" : "text-gray-100";
  const balanceColor = stats.positivePct > 60 ? "text-red-400" : stats.positivePct < 40 ? "text-blue-400" : "text-green-400";

  return (
    <div className="flex flex-col items-center justify-center min-h-screen bg-gray-950 text-white select-none">
      <div className="w-full max-w-2xl px-4">
        <div className="mb-3 text-center">
          <h1 className="text-2xl font-bold tracking-wide text-gray-100">Yunabi Mini Universe</h1>
          <p className="text-xs text-gray-500 mt-1">
            Phi field with memory feedback, noise, and entanglement — click or drag to interact
          </p>
        </div>

        <div
          className="relative w-full rounded-lg overflow-hidden border border-gray-800 shadow-2xl"
          style={{ aspectRatio: "1 / 1" }}
        >
          <canvas
            ref={canvasRef}
            width={600}
            height={600}
            className="w-full h-full cursor-crosshair"
            onMouseDown={() => { mouseDownRef.current = true; }}
            onMouseUp={() => { mouseDownRef.current = false; }}
            onMouseLeave={() => { mouseDownRef.current = false; }}
            onMouseMove={handleMouseMove}
            onTouchStart={(e) => {
              e.preventDefault();
              mouseDownRef.current = true;
              const canvas = canvasRef.current;
              if (!canvas || e.touches.length === 0) return;
              const touch = e.touches[0];
              mousePosRef.current = getGridPos(canvas, touch.clientX, touch.clientY);
            }}
            onTouchEnd={(e) => { e.preventDefault(); mouseDownRef.current = false; }}
            onTouchMove={handleTouchMove}
          />
          {!running && (
            <div className="absolute inset-0 flex items-center justify-center bg-black/50 pointer-events-none">
              <span className="text-white text-lg font-semibold tracking-widest opacity-80">PAUSED</span>
            </div>
          )}
        </div>

        <div className="mt-3 grid grid-cols-3 gap-2 sm:grid-cols-6">
          <StatBox label="Step" value={stats.step.toLocaleString()} />
          <StatBox label="Total Energy" value={stats.totalEnergy.toFixed(1)} color="text-yellow-400" />
          <StatBox label="Avg Field" value={stats.avgField.toFixed(3)} color={avgColor} />
          <StatBox label="Max / Min" value={
            isFinite(stats.maxVal) && isFinite(stats.minVal)
              ? `${stats.maxVal.toFixed(2)} / ${stats.minVal.toFixed(2)}`
              : "—"
          } />
          <StatBox label="Positive %" value={`${stats.positivePct.toFixed(1)}%`} color={balanceColor} />
          <StatBox label="Ω Memory" value={stats.omegaEnergy.toFixed(1)} color="text-purple-400" />
        </div>

        <div className="mt-3 flex flex-col gap-2">
          <div className="flex gap-2 justify-center flex-wrap">
            {modeConfig.map(({ mode: m, label, key, color, description }) => (
              <button
                key={m}
                onClick={() => changeMode(m)}
                className={`px-4 py-2 rounded text-sm font-medium transition-all border ${
                  mode === m
                    ? `${color} border-white/30 shadow-lg scale-105`
                    : "bg-gray-800 hover:bg-gray-700 border-gray-700"
                }`}
                title={description}
              >
                <span className="text-xs text-gray-400 mr-1">[{key}]</span> {label}
              </button>
            ))}
          </div>

          <div className="flex gap-2 justify-center">
            <button
              onClick={togglePause}
              className="px-4 py-2 rounded text-sm font-medium bg-gray-700 hover:bg-gray-600 border border-gray-600 transition-all"
            >
              {running ? "⏸ Pause" : "▶ Resume"} <span className="text-xs text-gray-400 ml-1">[Space]</span>
            </button>
            <button
              onClick={handleReset}
              className="px-4 py-2 rounded text-sm font-medium bg-gray-700 hover:bg-gray-600 border border-gray-600 transition-all"
            >
              ↺ Reset
            </button>
          </div>

          <div className="text-xs text-gray-600 text-center">
            α={ALPHA} β={BETA} γ={GAMMA} ωfb={OMEGA_FEEDBACK} ωdecay={OMEGA_DECAY} · grid {GRID_SIZE}×{GRID_SIZE}
          </div>
        </div>
      </div>
    </div>
  );
}
