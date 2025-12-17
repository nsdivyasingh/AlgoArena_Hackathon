
import React, { useEffect, useRef, useState } from "react";

const N = 10;
const EMPTY = 0;
const OBST = 1;
const START = 2;
const GOAL = 3;

const COLORS = {
  start: "#f97316",
  goal: "#a855f7",
  barrier: "#000000",
  path: "#facc15",
  open: "rgba(186,230,253,0.95)",
  closed: "rgba(254,205,211,0.95)",
  frontier: "#0d575c",
};

const ACTIONS = [
  { dr: -1, dc: 0 },
  { dr: 1, dc: 0 },
  { dr: 0, dc: -1 },
  { dr: 0, dc: 1 },
];

const initialGrid = () => {
  const g = Array.from({ length: N }, () => Array(N).fill(EMPTY));
  g[0][0] = START;
  g[N - 1][N - 1] = GOAL;
  return g;
};

const keyOf = ({ r, c }) => `${r},${c}`;

export default function MazeRunnerApp() {
  const [grid, setGrid] = useState(initialGrid);
  const [start, setStart] = useState({ r: 0, c: 0 });
  const [goal, setGoal] = useState({ r: N - 1, c: N - 1 });
  const [mode, setMode] = useState("obstacle");
  const [agentPos, setAgentPos] = useState(null);
  const [visited, setVisited] = useState({});
  const [shortestPath, setShortestPath] = useState([]);
  const [trainingHistory, setTrainingHistory] = useState([]);
  const [accuracy, setAccuracy] = useState(0);
  const [lossMetric, setLossMetric] = useState(0);
  const [confidenceMap, setConfidenceMap] = useState(() =>
    Array.from({ length: N }, () => Array(N).fill(0))
  );
  const [status, setStatus] = useState("Edit the grid, then press Run Agent.");
  const [running, setRunning] = useState(false);
  const [delayMs, setDelayMs] = useState(140);

  const cancelRef = useRef(false);
  const mouseDownRef = useRef(false);
  const gridRef = useRef(grid);
  const startRef = useRef(start);
  const goalRef = useRef(goal);

  useEffect(() => { gridRef.current = grid; }, [grid]);
  useEffect(() => { startRef.current = start; }, [start]);
  useEffect(() => { goalRef.current = goal; }, [goal]);

  function cellIsStart(r, c) {
    return startRef.current.r === r && startRef.current.c === c;
  }
  function cellIsGoal(r, c) {
    return goalRef.current.r === r && goalRef.current.c === c;
  }

  function handleCell(r, c) {
    setGrid((prev) => {
      const next = prev.map((row) => row.slice());
      if (mode === "obstacle") {
        if (!cellIsStart(r, c) && !cellIsGoal(r, c)) next[r][c] = OBST;
      } else if (mode === "erase") {
        if (!cellIsStart(r, c) && !cellIsGoal(r, c)) next[r][c] = EMPTY;
      } else if (mode === "start") {
        if (cellIsGoal(r, c)) return prev;
        next[start.r][start.c] = EMPTY;
        if (next[r][c] === OBST) next[r][c] = EMPTY;
        next[r][c] = START;
        setStart({ r, c });
        clearExploration("Start moved");
      } else if (mode === "goal") {
        if (cellIsStart(r, c)) return prev;
        next[goal.r][goal.c] = EMPTY;
        if (next[r][c] === OBST) next[r][c] = EMPTY;
        next[r][c] = GOAL;
        setGoal({ r, c });
        clearExploration("Goal moved");
      }
      return next;
    });
  }

  function clearExploration(message) {
    setVisited({});
    setShortestPath([]);
    setAgentPos(null);
    resetConfidenceMap();
    if (message) setStatus(message);
    cancelRef.current = false;
  }

  function resetConfidenceMap() {
    setConfidenceMap(Array.from({ length: N }, () => Array(N).fill(0)));
  }

  function resetGrid() {
    setGrid(initialGrid);
    setStart({ r: 0, c: 0 });
    setGoal({ r: N - 1, c: N - 1 });
    clearExploration("Grid reset");
  }

  async function startAgent() {
    if (running) return;
    clearExploration("Exploring full grid...");
    setRunning(true);
    cancelRef.current = false;

    const result = await runFullExplorationEpisode();
    if (cancelRef.current) return finishRun("Stopped.");

    if (result.path.length) {
      setShortestPath(result.path);
      setStatus(
        `Shortest path determined in ${result.stepsToGoal} steps after visiting ${result.explored} cells.`
      );
    } else {
      setStatus("Goal unreachable with current layout.");
    }

    updateTrainingStats({
      steps: result.stepsToGoal ?? 0,
      success: result.path.length > 0,
      loss: result.loss,
      trace: result.trace,
    });

    finishRun();
  }

  function stopAgent() {
    if (running) cancelRef.current = true;
  }

  function finishRun(message) {
    if (message) setStatus(message);
    setRunning(false);
    cancelRef.current = false;
    setAgentPos(null);
  }

  async function runFullExplorationEpisode() {
    setStatus("Exploring all reachable cells...");
    const snapshot = gridRef.current.map((row) => row.slice());
    const startPos = { ...startRef.current };
    const goalPos = { ...goalRef.current };
    const queue = [startPos];
    const startKey = keyOf(startPos);
    const visitedSet = new Set([startKey]);
    const parents = {};
    let goalKeyFound = startPos.r === goalPos.r && startPos.c === goalPos.c ? startKey : null;
    let explored = 0;
    const trace = [];
    const distStart = Array.from({ length: N }, () => Array(N).fill(Infinity));
    distStart[startPos.r][startPos.c] = 0;

    setVisited({ [startKey]: "open" });

    while (queue.length && !cancelRef.current) {
      const current = queue.shift();
      const currentKey = keyOf(current);
      setAgentPos({ r: current.r, c: current.c });
      setVisited((prev) => ({ ...prev, [currentKey]: "closed" }));
      trace.push({ r: current.r, c: current.c });
      explored++;

      for (const dir of ACTIONS) {
        const nr = current.r + dir.dr;
        const nc = current.c + dir.dc;
        if (nr < 0 || nr >= N || nc < 0 || nc >= N) continue;
        if (snapshot[nr][nc] === OBST) continue;
        const neighbor = { r: nr, c: nc };
        const nk = keyOf(neighbor);
        if (visitedSet.has(nk)) continue;
        visitedSet.add(nk);
        parents[nk] = currentKey;
        queue.push(neighbor);
        distStart[nr][nc] = distStart[current.r][current.c] + 1;
        setVisited((prev) => ({ ...prev, [nk]: "open" }));
        if (!goalKeyFound && neighbor.r === goalPos.r && neighbor.c === goalPos.c) {
          goalKeyFound = nk;
        }
      }

      await wait(delayMs);
    }

    let path = [];
    if (goalKeyFound) {
      path = backtrack(parents, goalPos, startPos);
    }
    const stepsToGoal = path.length ? path.length - 1 : null;
    const loss = path.length
      ? Math.max(0, (explored - path.length) / Math.max(1, explored))
      : 1;

    const distGoal = computeDistances(snapshot, goalPos);
    const confidence = buildConfidenceMatrix(distStart, distGoal, stepsToGoal);
    setConfidenceMap(confidence);

    return { path, explored, stepsToGoal, loss, trace };
  }

  function updateTrainingStats(entry) {
    setTrainingHistory((prev) => {
      const trimmed = [...prev, entry].slice(-30);
      const successes = trimmed.filter((e) => e.success).length;
      const avgLoss = trimmed.reduce((sum, e) => sum + e.loss, 0) / Math.max(1, trimmed.length);
      setAccuracy(trimmed.length ? successes / trimmed.length : 0);
      setLossMetric(avgLoss);
      return trimmed;
    });
  }

  function computeDistances(snapshot, origin) {
    const dist = Array.from({ length: N }, () => Array(N).fill(Infinity));
    const queue = [origin];
    dist[origin.r][origin.c] = 0;
    while (queue.length) {
      const current = queue.shift();
      const base = dist[current.r][current.c];
      for (const dir of ACTIONS) {
        const nr = current.r + dir.dr;
        const nc = current.c + dir.dc;
        if (nr < 0 || nr >= N || nc < 0 || nc >= N) continue;
        if (snapshot[nr][nc] === OBST) continue;
        if (dist[nr][nc] <= base + 1) continue;
        dist[nr][nc] = base + 1;
        queue.push({ r: nr, c: nc });
      }
    }
    return dist;
  }

  function buildConfidenceMatrix(distStart, distGoal, stepsToGoal) {
    const matrix = Array.from({ length: N }, () => Array(N).fill(0));
    if (stepsToGoal == null) return matrix;
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        const ds = distStart[r][c];
        const dg = distGoal[r][c];
        if (!Number.isFinite(ds) || !Number.isFinite(dg)) continue;
        const candidate = ds + dg;
        const extra = candidate - stepsToGoal;
        const confidence =
          extra <= 0 ? 1 : Math.max(0, 1 - extra / Math.max(1, stepsToGoal));
        matrix[r][c] = confidence;
      }
    }
    return matrix;
  }

  function backtrack(parents, end, startPos) {
    const result = [];
    let cursor = keyOf(end);
    const startKey = keyOf(startPos);
    while (cursor) {
      const [r, c] = cursor.split(",").map(Number);
      result.push({ r, c });
      if (cursor === startKey) break;
      cursor = parents[cursor];
    }
    return result.reverse();
  }

  function wait(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function cellColor(r, c) {
    if (cellIsStart(r, c)) return COLORS.start;
    if (cellIsGoal(r, c)) return COLORS.goal;
    if (grid[r][c] === OBST) return COLORS.barrier;
    return "#f8fafc";
  }

  function overlayColor(r, c) {
    const tag = visited[keyOf({ r, c })];
    if (!tag) return null;
    if (tag === "open") return COLORS.open;
    if (tag === "closed") return COLORS.closed;
    return null;
  }

  function onGridMouseDown(r, c) {
    mouseDownRef.current = true;
    handleCell(r, c);
  }

  function onGridMouseEnter(r, c) {
    if (!mouseDownRef.current) return;
    if (mode === "obstacle" || mode === "erase") handleCell(r, c);
  }

  const paintButton = (label, value) => (
    <button onClick={() => setMode(value)} style={mode === value ? btnOn : btnOff}>
      {label}
    </button>
  );

  return (
    <div
      onMouseUp={() => (mouseDownRef.current = false)}
      onMouseLeave={() => (mouseDownRef.current = false)}
      style={{
        minHeight: "100vh",
        background: "#020617",
        color: "#f8fafc",
        fontFamily: "Inter, system-ui, sans-serif",
        padding: 20,
      }}
    >
      <h2 style={{ margin: 0 }}>MazeRunner — Exhaustive Path Agent</h2>
      <p style={{ marginTop: 4, color: "#94a3b8" }}>
        Place obstacles, reposition start & goal, then watch the agent sweep the grid,
        log column-training samples, and finally explore every route to guarantee the shortest path.
      </p>

      <div style={{ display: "flex", gap: 16, marginTop: 16, flexWrap: "wrap" }}>
        <div style={{ background: "#0f172a", padding: 16, borderRadius: 12 }}>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 12 }}>
            {paintButton("Paint Obstacles", "obstacle")}
            {paintButton("Erase", "erase")}
            {paintButton("Set Start", "start")}
            {paintButton("Set Goal", "goal")}
          </div>

          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 12 }}>
            <button onClick={startAgent} style={{ ...actionBtn, background: "#16a34a" }} disabled={running}>
              Run Agent
            </button>
            <button onClick={stopAgent} style={{ ...actionBtn, background: "#f59e0b" }} disabled={!running}>
              Stop
            </button>
            <button onClick={resetGrid} style={{ ...actionBtn, background: "#ef4444" }} disabled={running}>
              Reset
            </button>
          </div>

          {/* <label style={{ fontSize: 13, color: "#cbd5f5" }}>
            Step delay: {delayMs} ms
            <input
              type="range"
              min="30"
              max="400"
              value={delayMs}
              onChange={(e) => setDelayMs(Number(e.target.value))}
              disabled={running}
              style={{ width: 200, display: "block" }}
            />
          </label> */}

          <div
            style={{
              marginTop: 12,
              display: "grid",
              gridTemplateColumns: `repeat(${N}, 38px)`,
              gap: 6,
              padding: 12,
              borderRadius: 12,
              background: "#020617",
            }}
          >
            {grid.map((row, r) =>
              row.map((_, c) => {
                const overlay = overlayColor(r, c);
                const onPath = shortestPath.some((p) => p.r === r && p.c === c);
                const isAgent = agentPos && agentPos.r === r && agentPos.c === c;
                return (
                  <div
                    key={`${r}-${c}`}
                    onMouseDown={() => onGridMouseDown(r, c)}
                    onMouseEnter={() => onGridMouseEnter(r, c)}
                    style={{
                      width: 38,
                      height: 38,
                      borderRadius: 8,
                      background: cellColor(r, c),
                      position: "relative",
                      cursor: "pointer",
                      boxShadow: "inset 0 0 0 1px rgba(15,23,42,0.45)",
                    }}
                  >
                    {overlay && (
                      <div
                        style={{
                          position: "absolute",
                          inset: 4,
                          borderRadius: 6,
                          background: overlay,
                        }}
                      />
                    )}
            {onPath && (
                      <div
                        style={{
                          position: "absolute",
                          inset: 2,
                          borderRadius: 6,
                  background: COLORS.path,
                        }}
                      />
                    )}
                    {isAgent && (
                      <div
                        style={{
                          position: "absolute",
                          inset: 10,
                          borderRadius: "50%",
                          background: "#3b82f6",
                          border: "2px solid #1e3a8a",
                        }}
                      />
                    )}
                  </div>
                );
              })
            )}
          </div>

          <div style={{ marginTop: 12, color: "#bae6fd", minHeight: 24 }}>{status}</div>
        </div>

        <div style={{ flex: 1, minWidth: 280, display: "flex", flexDirection: "column", gap: 16 }}>
          <div style={{ background: "#0f172a", padding: 14, borderRadius: 12 }}>
            <h4 style={{ margin: "0 0 8px 0" }}>Training History</h4>
            <div style={{ maxHeight: 180, overflowY: "auto", fontSize: 13, color: "#cbd5f5" }}>
              {trainingHistory.length === 0 ? (
                <div>No episodes yet. Run the agent to begin logging.</div>
              ) : (
                <ol style={{ margin: 0, paddingLeft: 18 }}>
                  {trainingHistory
                    .slice()
                    .reverse()
                    .map((entry, idx) => (
                      <li key={`hist-${idx}`} style={{ marginBottom: 8 }}>
                        <div>
                          Episode {trainingHistory.length - idx}:{" "}
                          {entry.success
                            ? `Success in ${entry.steps ?? 0} steps`
                            : "Failed to reach goal"}
                          {" — "}loss {entry.loss.toFixed(2)}
                        </div>
                        <div style={{ marginTop: 4, fontSize: 12, color: "#fcd34d" }}>
                          Steps:
                          <span style={{ color: "#cbd5f5" }}>
                            {entry.trace && entry.trace.length
                              ? entry.trace
                                  .map((step, i) => ` (${step.r},${step.c})${i < entry.trace.length - 1 ? " →" : ""}`)
                                  .join("")
                              : " N/A"}
                          </span>
                        </div>
                      </li>
                    ))}
                </ol>
              )}
            </div>
          </div>

          <div style={{ background: "#0f172a", padding: 14, borderRadius: 12 }}>
            <h4 style={{ margin: "0 0 8px 0" }}>Shortest Path (final route)</h4>
            {shortestPath.length === 0 ? (
              <div style={{ color: "#94a3b8" }}>No path determined yet.</div>
            ) : (
              <ol style={{ margin: 0, paddingLeft: 20, maxHeight: 200, overflowY: "auto" }}>
                {shortestPath.map((cell, idx) => (
                  <li key={`${cell.r}-${cell.c}-${idx}`}>({cell.r}, {cell.c})</li>
                ))}
              </ol>
            )}
          </div>

          <div style={{ background: "#0f172a", padding: 14, borderRadius: 12 }}>
            <h4 style={{ margin: "0 0 8px 0" }}>Confidence Heatmap</h4>
            <HeatmapGrid heatMap={confidenceMap} grid={grid} shortestPath={shortestPath} />
            <div style={{ marginTop: 8, color: "#94a3b8", fontSize: 13 }}>
              Black = barrier · Light blue = low confidence · Deep navy = high confidence · Gold outline = shortest path.
            </div>
          </div>

          {/* <div style={{ background: "#0f172a", padding: 14, borderRadius: 12, display: "flex", gap: 32 }}>
            <div>
              <div style={{ fontSize: 12, textTransform: "uppercase", color: "#94a3b8" }}>Accuracy</div>
              <div style={{ fontSize: 26, fontWeight: 700 }}>{(accuracy * 100).toFixed(1)}%</div>
            </div>
            <div>
              <div style={{ fontSize: 12, textTransform: "uppercase", color: "#94a3b8" }}>Avg Loss</div>
              <div style={{ fontSize: 26, fontWeight: 700 }}>{lossMetric.toFixed(3)}</div>
            </div>
          </div> */}
        </div>
      </div>
    </div>
  );
}

function HeatmapGrid({ heatMap, grid, shortestPath }) {
  const flat = heatMap.flat();
  const maxVal = Math.max(...flat, 1);
  const pathSet = new Set(shortestPath.map((p) => keyOf(p)));
  return (
    <div style={{ display: "grid", gridTemplateColumns: `repeat(${N}, 18px)`, gap: 3 }}>
      {heatMap.map((row, r) =>
        row.map((val, c) => (
          <div key={`heat-${r}-${c}`} style={{ position: "relative", width: 18, height: 18 }}>
            <div
              style={{
                width: 18,
                height: 18,
                borderRadius: 4,
                background: heatToColor(val, maxVal, grid, r, c),
              }}
            />
            {pathSet.has(`${r},${c}`) && (
              <div
                style={{
                  position: "absolute",
                  inset: 1,
                  borderRadius: 4,
                  border: "2px solid #facc15",
                }}
              />
            )}
          </div>
        ))
      )}
    </div>
  );
}

function heatToColor(value, maxValue, grid, r, c) {
  if (grid[r][c] === OBST) return COLORS.barrier;
  const ratio = maxValue <= 0 ? 0 : Math.min(1, value / maxValue);
  return interpolateConfidenceColor(ratio);
}

function interpolateConfidenceColor(t) {
  const palette = [
    [224, 242, 254],
    [186, 230, 253],
    [147, 197, 253],
    [96, 165, 250],
    [59, 130, 246],
    [30, 64, 175],
  ];
  const scaled = t * (palette.length - 1);
  const idx = Math.floor(scaled);
  const frac = scaled - idx;
  const c1 = palette[idx] ?? palette[palette.length - 1];
  const c2 = palette[Math.min(idx + 1, palette.length - 1)];
  const r = Math.round(c1[0] + (c2[0] - c1[0]) * frac);
  const g = Math.round(c1[1] + (c2[1] - c1[1]) * frac);
  const b = Math.round(c1[2] + (c2[2] - c1[2]) * frac);
  return `rgb(${r},${g},${b})`;
}

const btnOn = {
  padding: "8px 10px",
  borderRadius: 8,
  background: "#6366f1",
  color: "#fff",
  border: "none",
  cursor: "pointer",
};

const btnOff = {
  padding: "8px 10px",
  borderRadius: 8,
  background: "#e2e8f0",
  color: "#111827",
  border: "none",
  cursor: "pointer",
};

const actionBtn = {
  padding: "8px 12px",
  borderRadius: 8,
  background: "#475569",
  color: "#fff",
  border: "none",
  cursor: "pointer",
};

