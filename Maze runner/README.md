# MazeRunner - Interactive Path Finding Agent

A real-time interactive path-finding visualization tool that demonstrates exhaustive grid exploration using Breadth-First Search (BFS) with confidence-based heatmap visualization. Watch an autonomous agent explore every reachable cell in a 10×10 grid maze before determining the shortest path.

![MazeRunner Demo](https://img.shields.io/badge/Status-Active-success) ![React](https://img.shields.io/badge/React-18-blue) ![Vite](https://img.shields.io/badge/Vite-7.2-purple)

## 🎯 Overview

MazeRunner is a web-based application that allows users to:
- Design custom mazes by placing obstacles on a 10×10 grid
- Set start and goal positions dynamically
- Watch an agent perform exhaustive exploration using BFS
- Visualize path confidence scores through an interactive heatmap
- Track training history with detailed step-by-step logs

The agent guarantees finding the shortest path by exploring **all reachable cells** before reconstructing the optimal route, making it perfect for educational purposes and algorithm visualization.

## ✨ Features

### Interactive Grid Editor
- **Paint Obstacles**: Click and drag to place barriers (black cells)
- **Erase Cells**: Remove obstacles by clicking on them
- **Set Start Point**: Click any cell to set the orange starting position
- **Set Goal Point**: Click any cell to set the purple goal position
- **Real-time Updates**: Grid changes instantly reflect in the visualization

### Exhaustive Exploration Agent
- **Breadth-First Search (BFS)**: Guarantees shortest path by exploring all reachable cells
- **Step-by-Step Animation**: Watch the agent move cell-by-cell in real-time
- **Visual State Tracking**: 
  - **Light Blue**: Open nodes (currently being considered)
  - **Pastel Red**: Closed nodes (already evaluated)
  - **Yellow**: Final shortest path
- **Cancellable**: Stop the agent at any time during exploration

### Confidence-Based Heatmap
- **Dynamic Confidence Scores**: Each cell receives a confidence value (0-1) based on its potential to be part of a shortest path
- **Blue Gradient Visualization**: 
  - **Pale Blue**: Low confidence (unlikely to be on optimal path)
  - **Deep Navy**: High confidence (likely to be on optimal path)
- **Shortest Path Overlay**: Gold outline highlights the actual shortest path on the heatmap
- **Real-time Updates**: Heatmap recalculates after each exploration episode

### Training History & Metrics
- **Episode Logging**: Tracks the last 30 exploration episodes
- **Step-by-Step Traces**: Each episode shows the complete sequence of cells visited
- **Success/Failure Tracking**: Records whether the goal was reached
- **Loss Metric**: Calculates exploration efficiency (extra cells explored vs. optimal path length)
- **Accuracy Calculation**: Percentage of successful episodes

## 🚀 Getting Started

### Prerequisites
- Node.js (v16 or higher)
- npm or yarn package manager

### Installation

1. **Clone or navigate to the project directory:**
   ```bash
   cd "Maze runner/mazerunner"
   ```

2. **Install dependencies:**
   ```bash
   npm install
   ```

3. **Start the development server:**
   ```bash
   npm run dev
   ```

4. **Open your browser:**
   - The terminal will display a localhost URL (typically `http://localhost:5173`)
   - Open this URL in your browser

### Building for Production

```bash
npm run build
npm run preview
```

## 📖 Usage Guide

### Creating a Maze

1. **Select a mode** using the buttons at the top:
   - **Paint Obstacles**: Click or drag to place barriers
   - **Erase**: Remove obstacles
   - **Set Start**: Click a cell to place the orange start point
   - **Set Goal**: Click a cell to place the purple goal point

2. **Design your maze** by placing obstacles strategically

### Running the Agent

1. Click the **"Run Agent"** button (green button)
2. Watch the agent explore:
   - The agent will visit every reachable cell
   - Open nodes appear in light blue
   - Closed nodes appear in pastel red
   - The agent's current position is shown as a blue circle
3. Once exploration completes:
   - The shortest path is highlighted in yellow
   - The confidence heatmap updates
   - Training history logs the episode

### Understanding the Visualization

**Main Grid Colors:**
- 🟠 **Orange**: Start position
- 🟣 **Purple**: Goal position
- ⬛ **Black**: Obstacles/barriers
- 🟡 **Yellow**: Shortest path cells
- 🔵 **Light Blue**: Open nodes (in exploration queue)
- 🔴 **Pastel Red**: Closed nodes (already evaluated)

**Heatmap Colors:**
- **Pale Blue → Deep Navy**: Confidence gradient (low → high)
- **Black**: Obstacles
- **Gold Outline**: Shortest path overlay

## 🏗️ Project Structure

```
Maze runner/
├── README.md                 # This file
└── mazerunner/               # Main application directory
    ├── index.html            # HTML entry point
    ├── package.json          # Dependencies and scripts
    ├── package-lock.json     # Dependency lock file
    ├── tsconfig.json         # TypeScript configuration
    └── src/
        ├── main.tsx          # React entry point
        ├── MazeRunnerApp.jsx # Main application component
        └── declarations.d.ts # TypeScript declarations for JSX
```

## 🔬 Algorithm Details

### Breadth-First Search (BFS)
The agent uses BFS to guarantee finding the shortest path:

1. **Initialization**: Start from the start position, add it to the queue
2. **Exploration Loop**:
   - Dequeue the front cell
   - Mark it as "closed" (evaluated)
   - Check all 4 neighbors (up, down, left, right)
   - Add unvisited, non-obstacle neighbors to the queue as "open"
   - Track parent relationships for path reconstruction
3. **Path Reconstruction**: Once the goal is found, backtrack using parent pointers
4. **Distance Calculation**: Compute distance matrices from start and goal
5. **Confidence Scoring**: Calculate confidence for each cell based on its potential to be on a shortest path

### Confidence Score Calculation
For each cell `(r, c)`:
```
confidence = 1.0 if (distStart[r][c] + distGoal[r][c] == optimalPathLength)
confidence = max(0, 1.0 - penalty) otherwise
```
Where `penalty` increases with deviation from the optimal path length.

## 🛠️ Tech Stack

- **React 18**: UI framework with hooks
- **TypeScript**: Type safety and modern JavaScript features
- **Vite 7.2** (rolldown): Fast build tool and dev server
- **Vanilla CSS-in-JS**: Inline styles for component styling
- **No External Dependencies**: Pure React implementation

## 📊 Key Metrics

The application tracks:
- **Steps to Goal**: Number of moves in the shortest path
- **Cells Explored**: Total cells visited during exploration
- **Loss**: Efficiency metric = `(explored - pathLength) / explored`
- **Accuracy**: Percentage of successful episodes (last 30)
- **Average Loss**: Mean loss across recent episodes

## 🎨 Color Scheme Reference

| Element | Color | Hex Code |
|---------|-------|----------|
| Start | Orange | `#f97316` |
| Goal | Purple | `#a855f7` |
| Barriers | Black | `#000000` |
| Path | Yellow | `#facc15` |
| Open Nodes | Light Blue | `rgba(186,230,253,0.95)` |
| Closed Nodes | Pastel Red | `rgba(254,205,211,0.95)` |
| Agent Position | Blue Circle | `#3b82f6` |

## 🔧 Configuration

### Adjusting Animation Speed
The agent's movement delay is currently set to 140ms per step. To modify:
- Edit `delayMs` state in `MazeRunnerApp.jsx` (line 52)
- Or add a slider control in the UI

### Grid Size
The grid is fixed at 10×10. To change:
- Modify the `N` constant in `MazeRunnerApp.jsx` (line 4)

## 🐛 Known Limitations

- Grid size is fixed at 10×10
- No save/load functionality for maze configurations
- Training history is limited to the last 30 episodes
- No export functionality for training data

## 🚧 Future Enhancements

Potential improvements:
- [ ] Configurable grid size
- [ ] Save/load maze configurations
- [ ] Multiple algorithm options (A*, Dijkstra, etc.)
- [ ] Export training data as JSON/CSV
- [ ] Performance metrics (time taken, memory usage)
- [ ] Multiple agent visualization
- [ ] Maze generation algorithms

## 📝 License

MIT License - Feel free to use, modify, and distribute this project for educational or commercial purposes.

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Submit pull requests
- Improve documentation

## 📧 Support

For questions or issues, please open an issue on the project repository.

---

**Built with ❤️ using React and Vite**
