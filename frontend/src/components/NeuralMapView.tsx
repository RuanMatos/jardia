import { useEffect, useMemo, useRef, useState } from 'react';
import {
  CheckCircle2,
  Eye,
  EyeOff,
  Maximize2,
  Network,
  Pause,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { jardaApi } from '../api';
import type { EpistemicType, Neuron, Synapse } from '../types';

const TYPE_COLORS: Record<EpistemicType, { hex: string; glow: string; label: string }> = {
  FATO: { hex: '#34d399', glow: 'rgba(52, 211, 153, 0.85)', label: 'Fato' },
  REGRA: { hex: '#38bdf8', glow: 'rgba(56, 189, 248, 0.85)', label: 'Regra' },
  HIPOTESE: { hex: '#fbbf24', glow: 'rgba(251, 191, 36, 0.85)', label: 'Hipótese' },
  EPISODIO: { hex: '#c084fc', glow: 'rgba(192, 132, 252, 0.85)', label: 'Episódio' },
  PREFERENCIA: { hex: '#f472b6', glow: 'rgba(244, 114, 182, 0.85)', label: 'Preferência' },
};

interface Vec3 {
  x: number;
  y: number;
  z: number;
}

interface ProjectedNode {
  neuron: Neuron;
  sx: number;
  sy: number;
  depth: number;
  scale: number;
  radius: number;
}

function hashString(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function seededRand(seed: number): number {
  const x = Math.sin(seed) * 10000;
  return x - Math.floor(x);
}

/**
 * Gera uma coordenada 3D em formato de cérebro bilateral + constelação orgânica
 * agrupando por tipo epistêmico (córtex frontal, temporal, límbico, etc.).
 */
function neuronToBrain3D(n: Neuron, idx: number): Vec3 {
  const h = hashString(n.id);
  const u = seededRand(h + 1);
  const v = seededRand(h + 2);
  const w = seededRand(h + 3);

  const hemisphere = idx % 2 === 0 ? 1 : -1;
  const theta = u * Math.PI * 2;
  const phi = Math.acos(2 * v - 1);
  const r = 0.45 + 0.55 * Math.cbrt(w);

  // Base elipsoide cerebral bilateral
  let x = hemisphere * (28 + Math.abs(Math.sin(phi) * Math.cos(theta)) * 125 * r);
  let y = Math.cos(phi) * 105 * r;
  let z = Math.sin(phi) * Math.sin(theta) * 155 * r;

  // Pequeno viés regional por tipo epistêmico
  switch (n.epistemic_type) {
    case 'FATO':
      z += 28;
      y -= 15;
      break;
    case 'REGRA':
      y -= 35;
      break;
    case 'HIPOTESE':
      z -= 25;
      y -= 10;
      break;
    case 'EPISODIO':
      z -= 45;
      y += 28;
      break;
    case 'PREFERENCIA':
      x *= 0.65;
      y += 45;
      break;
  }

  return { x, y, z };
}

function rotatePoint(p: Vec3, yaw: number, pitch: number): Vec3 {
  const cosY = Math.cos(yaw);
  const sinY = Math.sin(yaw);
  const x1 = p.x * cosY - p.z * sinY;
  const z1 = p.x * sinY + p.z * cosY;

  const cosP = Math.cos(pitch);
  const sinP = Math.sin(pitch);
  const y2 = p.y * cosP - z1 * sinP;
  const z2 = p.y * sinP + z1 * cosP;

  return { x: x1, y: y2, z: z2 };
}

export function NeuralMapView() {
  const [neurons, setNeurons] = useState<Neuron[]>([]);
  const [synapses, setSynapses] = useState<Synapse[]>([]);
  const [loading, setLoading] = useState(false);
  const [filterType, setFilterType] = useState<string>('ALL');
  const [searchTerm, setSearchTerm] = useState('');
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [autoRotate, setAutoRotate] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [showInspector, setShowInspector] = useState(true);
  const [newContent, setNewContent] = useState('');
  const [newType, setNewType] = useState<EpistemicType>('HIPOTESE');

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const projectedRef = useRef<ProjectedNode[]>([]);
  const cameraRef = useRef({ yaw: 0.45, pitch: 0.18, zoom: 1.05 });
  const dragRef = useRef<{ active: boolean; lastX: number; lastY: number; moved: boolean }>({
    active: false,
    lastX: 0,
    lastY: 0,
    moved: false,
  });

  async function loadGraph() {
    setLoading(true);
    try {
      const data = await jardaApi.getGraph();
      setNeurons(data.neurons ?? []);
      setSynapses(data.synapses ?? []);
      if (!selectedId && data.neurons?.length > 0) {
        setSelectedId(data.neurons[0].id);
      }
    } catch (e) {
      console.error('Erro ao carregar mapa neural:', e);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadGraph();
  }, []);

  const visibleNeurons = useMemo(() => {
    return neurons
      .filter((n) => n.status !== 'INVALIDATED' && n.status !== 'PRUNED')
      .filter((n) => filterType === 'ALL' || n.epistemic_type === filterType)
      .filter((n) => !searchTerm.trim() || n.content.toLowerCase().includes(searchTerm.toLowerCase()));
  }, [neurons, filterType, searchTerm]);

  const coords3D = useMemo(() => {
    const map = new Map<string, Vec3>();
    visibleNeurons.forEach((n, idx) => {
      map.set(n.id, neuronToBrain3D(n, idx));
    });
    return map;
  }, [visibleNeurons]);

  // Pontos fantasma para silhueta neural orgânica de fundo (referências 1 e 2)
  const ghostMesh = useMemo(() => {
    const pts: Array<{ p: Vec3; color: string }> = [];
    const palette = ['#38bdf8', '#c084fc', '#f472b6', '#34d399', '#fbbf24'];
    for (let i = 0; i < 90; i++) {
      const hemi = i % 2 === 0 ? 1 : -1;
      const t = seededRand(i * 13 + 7) * Math.PI * 2;
      const ph = Math.acos(2 * seededRand(i * 29 + 3) - 1);
      const rad = 0.72 + 0.28 * seededRand(i * 41 + 11);
      pts.push({
        p: {
          x: hemi * (22 + Math.abs(Math.sin(ph) * Math.cos(t)) * 135 * rad),
          y: Math.cos(ph) * 112 * rad,
          z: Math.sin(ph) * Math.sin(t) * 165 * rad,
        },
        color: palette[i % palette.length],
      });
    }
    const edges: Array<[number, number]> = [];
    for (let i = 0; i < pts.length; i++) {
      for (let j = i + 1; j < pts.length; j++) {
        const dx = pts[i].p.x - pts[j].p.x;
        const dy = pts[i].p.y - pts[j].p.y;
        const dz = pts[i].p.z - pts[j].p.z;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < 3400 && (i + j) % 3 === 0) {
          edges.push([i, j]);
        }
      }
    }
    return { pts, edges };
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let animId = 0;
    let startTime = performance.now();

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(1, Math.floor(rect.width * dpr));
      canvas.height = Math.max(1, Math.floor(rect.height * dpr));
    };

    resize();
    window.addEventListener('resize', resize);

    const render = (now: number) => {
      const t = (now - startTime) * 0.001;
      if (autoRotate && !dragRef.current.active) {
        cameraRef.current.yaw += 0.0032;
      }

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = canvas.width;
      const h = canvas.height;
      const cx = w / 2;
      const cy = h / 2;
      const fov = 560 * cameraRef.current.zoom * dpr;

      // Fundo espacial profundo (estilo referências 1 e 3)
      const bg = ctx.createRadialGradient(cx, cy, 20, cx, cy, Math.max(w, h) * 0.72);
      bg.addColorStop(0, '#0c1528');
      bg.addColorStop(0.55, '#070b16');
      bg.addColorStop(1, '#03050a');
      ctx.globalCompositeOperation = 'source-over';
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      const { yaw, pitch } = cameraRef.current;
      const project = (v: Vec3) => {
        const r = rotatePoint(v, yaw, pitch);
        const zDist = 470 + r.z;
        const scale = zDist > 40 ? fov / zDist : 0.05;
        return { sx: cx + r.x * scale, sy: cy + r.y * scale, depth: r.z, scale };
      };

      // 1. Malha orgânica de fundo (filamentos sutis)
      const ghostProj = ghostMesh.pts.map((g) => ({ ...project(g.p), color: g.color }));
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      for (const [i, j] of ghostMesh.edges) {
        const a = ghostProj[i];
        const b = ghostProj[j];
        const alpha = Math.max(0.02, Math.min(0.11, 0.08 - (a.depth + b.depth) * 0.0002));
        ctx.strokeStyle = `rgba(99, 179, 237, ${alpha})`;
        ctx.lineWidth = 0.8 * dpr;
        ctx.beginPath();
        ctx.moveTo(a.sx, a.sy);
        ctx.lineTo(b.sx, b.sy);
        ctx.stroke();
      }
      for (const gp of ghostProj) {
        ctx.fillStyle = gp.color;
        ctx.globalAlpha = 0.14;
        ctx.beginPath();
        ctx.arc(gp.sx, gp.sy, Math.max(1, 1.4 * gp.scale), 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();

      // 2. Projetar neurônios reais
      const projMap = new Map<string, ProjectedNode>();
      const projectedList: ProjectedNode[] = [];
      for (const n of visibleNeurons) {
        const base = coords3D.get(n.id);
        if (!base) continue;
        // Leve respiração orgânica
        const pulse = Math.sin(t * 1.4 + hashString(n.id) * 0.001) * 2.2;
        const p = project({ x: base.x, y: base.y + pulse, z: base.z });
        const nodeRadius = (5.5 + Math.min(9, n.weight * 7) + n.activation * 4) * Math.max(0.55, p.scale * 0.72);
        const item: ProjectedNode = { neuron: n, ...p, radius: nodeRadius };
        projMap.set(n.id, item);
        projectedList.push(item);
      }

      // 3. Sinapses luminosas + pulsos viajantes (referência 3)
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      for (let idx = 0; idx < synapses.length; idx++) {
        const syn = synapses[idx];
        const a = projMap.get(syn.source_id);
        const b = projMap.get(syn.target_id);
        if (!a || !b) continue;

        const isConflict = syn.weight_e < 0;
        const isHighlighted =
          selectedId === syn.source_id ||
          selectedId === syn.target_id ||
          hoveredId === syn.source_id ||
          hoveredId === syn.target_id;

        const strength = Math.min(1, Math.max(0.2, Math.abs(syn.weight_e)));
        const baseAlpha = isHighlighted ? 0.85 : 0.24 * strength;

        const grad = ctx.createLinearGradient(a.sx, a.sy, b.sx, b.sy);
        if (isConflict) {
          grad.addColorStop(0, `rgba(244, 63, 94, ${baseAlpha})`);
          grad.addColorStop(1, `rgba(236, 72, 153, ${baseAlpha})`);
        } else {
          const cA = TYPE_COLORS[a.neuron.epistemic_type]?.hex ?? '#38bdf8';
          const cB = TYPE_COLORS[b.neuron.epistemic_type]?.hex ?? '#c084fc';
          grad.addColorStop(0, cA);
          grad.addColorStop(1, cB);
        }

        ctx.strokeStyle = grad;
        ctx.globalAlpha = isHighlighted ? 0.9 : 0.38 * strength;
        ctx.lineWidth = (isHighlighted ? 2.1 : 1.05) * dpr;
        if (isConflict) ctx.setLineDash([4 * dpr, 4 * dpr]);
        else ctx.setLineDash([]);

        // Curva orgânica suave
        const mx = (a.sx + b.sx) / 2 + (a.sy - b.sy) * 0.08;
        const my = (a.sy + b.sy) / 2 + (b.sx - a.sx) * 0.08;
        ctx.beginPath();
        ctx.moveTo(a.sx, a.sy);
        ctx.quadraticCurveTo(mx, my, b.sx, b.sy);
        ctx.stroke();

        // Pulso de energia trafegando pela sinapse
        const packetT = (t * (0.35 + strength * 0.45) + idx * 0.17) % 1;
        const inv = 1 - packetT;
        const px = inv * inv * a.sx + 2 * inv * packetT * mx + packetT * packetT * b.sx;
        const py = inv * inv * a.sy + 2 * inv * packetT * my + packetT * packetT * b.sy;
        ctx.setLineDash([]);
        ctx.globalAlpha = isHighlighted ? 0.95 : 0.55;
        ctx.fillStyle = isConflict ? '#fb7185' : '#e0f2fe';
        ctx.beginPath();
        ctx.arc(px, py, (isHighlighted ? 2.4 : 1.5) * dpr, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();

      // 4. Ordenar neurônios por profundidade (back-to-front) e renderizar esferas 3D com halo
      projectedList.sort((a, b) => b.depth - a.depth);
      projectedRef.current = projectedList;

      for (const item of projectedList) {
        const { neuron, sx, sy, radius, depth } = item;
        const palette = TYPE_COLORS[neuron.epistemic_type] ?? TYPE_COLORS.HIPOTESE;
        const isSelected = neuron.id === selectedId;
        const isHovered = neuron.id === hoveredId;
        const depthAlpha = Math.max(0.35, Math.min(1, 1 - depth / 420));

        // Halo bioluminescente
        ctx.save();
        ctx.globalCompositeOperation = 'lighter';
        const haloRadius = radius * (isSelected || isHovered ? 3.2 : 2.1 + neuron.activation * 0.9);
        const halo = ctx.createRadialGradient(sx, sy, radius * 0.2, sx, sy, haloRadius);
        halo.addColorStop(0, palette.glow);
        halo.addColorStop(1, 'rgba(0,0,0,0)');
        ctx.globalAlpha = (isSelected || isHovered ? 0.75 : 0.35 + neuron.activation * 0.3) * depthAlpha;
        ctx.fillStyle = halo;
        ctx.beginPath();
        ctx.arc(sx, sy, haloRadius, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();

        // Esfera 3D com brilho especular (referência 2)
        ctx.save();
        ctx.globalAlpha = depthAlpha;
        const sphere = ctx.createRadialGradient(
          sx - radius * 0.32,
          sy - radius * 0.32,
          radius * 0.1,
          sx,
          sy,
          radius,
        );
        sphere.addColorStop(0, '#ffffff');
        sphere.addColorStop(0.35, palette.hex);
        sphere.addColorStop(1, '#090d16');
        ctx.fillStyle = sphere;
        ctx.beginPath();
        ctx.arc(sx, sy, radius, 0, Math.PI * 2);
        ctx.fill();

        if (isSelected || isHovered) {
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 2 * dpr;
          ctx.beginPath();
          ctx.arc(sx, sy, radius + 3 * dpr, 0, Math.PI * 2);
          ctx.stroke();
        }

        // Rótulo legível para nós selecionados, em hover ou de destaque
        if (showLabels && (isSelected || isHovered || neuron.activation >= 0.45 || projectedList.length <= 24)) {
          const label = neuron.content.length > 26 ? `${neuron.content.slice(0, 26)}…` : neuron.content;
          ctx.font = `${Math.round((isSelected ? 11.5 : 10) * dpr)}px Inter, system-ui, sans-serif`;
          ctx.textAlign = 'center';
          ctx.fillStyle = isSelected ? '#ffffff' : 'rgba(226, 232, 240, 0.86)';
          ctx.fillText(label, sx, sy + radius + 13 * dpr);
        }
        ctx.restore();
      }

      animId = requestAnimationFrame(render);
    };

    animId = requestAnimationFrame(render);
    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener('resize', resize);
    };
  }, [visibleNeurons, synapses, coords3D, ghostMesh, autoRotate, showLabels, selectedId, hoveredId]);

  function hitTest(clientX: number, clientY: number): Neuron | null {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const x = (clientX - rect.left) * dpr;
    const y = (clientY - rect.top) * dpr;

    // Iterar de frente para trás (fim do array ordenado back-to-front)
    const list = projectedRef.current;
    for (let i = list.length - 1; i >= 0; i--) {
      const node = list[i];
      const dx = x - node.sx;
      const dy = y - node.sy;
      const hitR = Math.max(node.radius + 6 * dpr, 12 * dpr);
      if (dx * dx + dy * dy <= hitR * hitR) {
        return node.neuron;
      }
    }
    return null;
  }

  const selectedNeuron = useMemo(
    () => neurons.find((n) => n.id === selectedId) ?? null,
    [neurons, selectedId],
  );

  async function handleAddNeuron() {
    if (!newContent.trim()) return;
    await jardaApi.addNeuron({
      content: newContent.trim(),
      epistemic_type: newType,
      confidence: newType === 'FATO' ? 0.9 : 0.6,
    });
    setNewContent('');
    await loadGraph();
  }

  async function handlePromote(id: string) {
    await jardaApi.promoteNeuron(id, 0.92);
    await loadGraph();
  }

  async function handleInvalidate(id: string) {
    await jardaApi.invalidateNeuron(id, true);
    await loadGraph();
  }

  return (
    <div className="relative h-[calc(100vh-5.5rem)] min-h-[540px] rounded-3xl overflow-hidden border border-white/10 bg-[#05070e] shadow-2xl">
      {/* Canvas 3D Full-bleed */}
      <canvas
        ref={canvasRef}
        onMouseDown={(e) => {
          dragRef.current = { active: true, lastX: e.clientX, lastY: e.clientY, moved: false };
        }}
        onMouseMove={(e) => {
          if (dragRef.current.active) {
            const dx = e.clientX - dragRef.current.lastX;
            const dy = e.clientY - dragRef.current.lastY;
            if (Math.abs(dx) > 2 || Math.abs(dy) > 2) dragRef.current.moved = true;
            cameraRef.current.yaw += dx * 0.006;
            cameraRef.current.pitch = Math.max(-1.2, Math.min(1.2, cameraRef.current.pitch + dy * 0.006));
            dragRef.current.lastX = e.clientX;
            dragRef.current.lastY = e.clientY;
          } else {
            const hit = hitTest(e.clientX, e.clientY);
            setHoveredId(hit?.id ?? null);
          }
        }}
        onMouseUp={(e) => {
          const wasClick = !dragRef.current.moved;
          dragRef.current.active = false;
          if (wasClick) {
            const hit = hitTest(e.clientX, e.clientY);
            if (hit) {
              setSelectedId(hit.id);
              setShowInspector(true);
            }
          }
        }}
        onMouseLeave={() => {
          dragRef.current.active = false;
          setHoveredId(null);
        }}
        onWheel={(e) => {
          e.preventDefault();
          const delta = e.deltaY > 0 ? -0.08 : 0.08;
          cameraRef.current.zoom = Math.max(0.55, Math.min(2.2, cameraRef.current.zoom + delta));
        }}
        className={`w-full h-full block ${hoveredId ? 'cursor-pointer' : 'cursor-grab active:cursor-grabbing'}`}
      />

      {/* Barra Flutuante Superior (Glassmorphism) */}
      <div className="absolute top-3 left-3 right-3 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
        <div className="pointer-events-auto flex items-center gap-2.5 px-3.5 py-2 rounded-2xl bg-[#0b101d]/75 backdrop-blur-md border border-white/10">
          <Network className="w-4 h-4 text-sky-400" />
          <div>
            <div className="text-xs font-semibold text-white flex items-center gap-1.5">
              <span>Mapa Neural 3D</span>
              <Sparkles className="w-3 h-3 text-sky-400" />
            </div>
            <div className="text-[10px] text-slate-400 font-mono">
              {visibleNeurons.length} neurônios · {synapses.length} sinapses · arraste para girar
            </div>
          </div>
        </div>

        <div className="pointer-events-auto flex flex-wrap items-center gap-1.5 px-2.5 py-1.5 rounded-2xl bg-[#0b101d]/75 backdrop-blur-md border border-white/10">
          <div className="flex items-center gap-1.5 bg-white/5 border border-white/10 rounded-xl px-2.5 py-1">
            <Search className="w-3.5 h-3.5 text-slate-400" />
            <input
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              placeholder="Buscar conceito..."
              className="bg-transparent text-xs text-slate-200 placeholder-slate-500 focus:outline-none w-32"
            />
          </div>

          <button
            onClick={() => setAutoRotate((v) => !v)}
            title={autoRotate ? 'Pausar rotação' : 'Rotação automática'}
            className="p-1.5 rounded-xl bg-white/5 hover:bg-white/10 text-slate-200 border border-white/10 cursor-pointer"
          >
            {autoRotate ? <Pause className="w-3.5 h-3.5 text-sky-400" /> : <Play className="w-3.5 h-3.5" />}
          </button>

          <button
            onClick={() => setShowLabels((v) => !v)}
            title={showLabels ? 'Ocultar rótulos' : 'Mostrar rótulos'}
            className="p-1.5 rounded-xl bg-white/5 hover:bg-white/10 text-slate-200 border border-white/10 cursor-pointer"
          >
            {showLabels ? <Eye className="w-3.5 h-3.5 text-sky-400" /> : <EyeOff className="w-3.5 h-3.5" />}
          </button>

          <button
            onClick={() => {
              cameraRef.current = { yaw: 0.45, pitch: 0.18, zoom: 1.05 };
            }}
            title="Resetar câmera"
            className="p-1.5 rounded-xl bg-white/5 hover:bg-white/10 text-slate-200 border border-white/10 cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>

          <button
            onClick={loadGraph}
            disabled={loading}
            title="Atualizar grafo"
            className="p-1.5 rounded-xl bg-white/5 hover:bg-white/10 text-slate-200 border border-white/10 cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin text-sky-400' : ''}`} />
          </button>

          <button
            onClick={() => setShowInspector((v) => !v)}
            title="Alternar inspetor"
            className="p-1.5 rounded-xl bg-white/5 hover:bg-white/10 text-slate-200 border border-white/10 cursor-pointer"
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Legenda / Filtros Flutuantes Inferiores */}
      <div className="absolute bottom-3 left-3 flex flex-wrap items-center gap-1.5 px-3 py-2 rounded-2xl bg-[#0b101d]/75 backdrop-blur-md border border-white/10">
        <button
          onClick={() => setFilterType('ALL')}
          className={`px-2.5 py-1 rounded-full text-[11px] font-medium transition cursor-pointer ${
            filterType === 'ALL' ? 'bg-white/15 text-white' : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          Todos
        </button>
        {(Object.entries(TYPE_COLORS) as Array<[EpistemicType, { hex: string; glow: string; label: string }]>).map(
          ([type, cfg]) => (
            <button
              key={type}
              onClick={() => setFilterType(filterType === type ? 'ALL' : type)}
              className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-medium transition cursor-pointer ${
                filterType === type ? 'bg-white/15 text-white' : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <span
                className="w-2 h-2 rounded-full"
                style={{ backgroundColor: cfg.hex, boxShadow: `0 0 8px ${cfg.hex}` }}
              />
              {cfg.label}
            </button>
          ),
        )}
      </div>

      {/* Painel Inspetor Flutuante à Direita */}
      {showInspector && (
        <div className="absolute top-16 right-3 bottom-3 w-80 max-w-[calc(100%-1.5rem)] flex flex-col gap-3 overflow-y-auto pointer-events-auto">
          <div className="bg-[#0b101d]/85 backdrop-blur-xl border border-white/15 rounded-2xl p-4 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Neurônio Selecionado
              </h3>
              <button
                onClick={() => setShowInspector(false)}
                className="text-[11px] text-slate-500 hover:text-slate-300 cursor-pointer"
              >
                Ocultar
              </button>
            </div>

            {selectedNeuron ? (
              <div className="space-y-3 text-xs">
                <div className="flex items-center justify-between">
                  <span
                    className="px-2.5 py-0.5 rounded-full font-medium text-[11px]"
                    style={{
                      backgroundColor: `${TYPE_COLORS[selectedNeuron.epistemic_type].hex}22`,
                      color: TYPE_COLORS[selectedNeuron.epistemic_type].hex,
                    }}
                  >
                    {selectedNeuron.epistemic_type}
                  </span>
                  <span className="font-mono text-slate-500">{selectedNeuron.id.slice(0, 12)}</span>
                </div>
                <p className="text-sm text-slate-100 leading-relaxed">{selectedNeuron.content}</p>
                <div className="grid grid-cols-3 gap-2 text-center bg-black/40 rounded-xl p-2.5 border border-white/10 font-mono">
                  <div>
                    <div className="text-[10px] text-slate-500">Confiança ε</div>
                    <div className="text-slate-200">{selectedNeuron.confidence.toFixed(2)}</div>
                  </div>
                  <div>
                    <div className="text-[10px] text-slate-500">Ativação a</div>
                    <div className="text-sky-300">{selectedNeuron.activation.toFixed(2)}</div>
                  </div>
                  <div>
                    <div className="text-[10px] text-slate-500">Peso w</div>
                    <div className="text-emerald-300">{selectedNeuron.weight.toFixed(2)}</div>
                  </div>
                </div>
                <div className="flex gap-2">
                  {selectedNeuron.epistemic_type !== 'FATO' && (
                    <button
                      onClick={() => handlePromote(selectedNeuron.id)}
                      className="flex-1 flex items-center justify-center gap-1 px-3 py-1.5 rounded-xl bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/40 text-emerald-300 cursor-pointer"
                    >
                      <CheckCircle2 className="w-3.5 h-3.5" /> Promover FATO
                    </button>
                  )}
                  <button
                    onClick={() => handleInvalidate(selectedNeuron.id)}
                    className="flex-1 flex items-center justify-center gap-1 px-3 py-1.5 rounded-xl bg-rose-500/20 hover:bg-rose-500/30 border border-rose-500/40 text-rose-300 cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" /> Invalidar
                  </button>
                </div>
              </div>
            ) : (
              <p className="text-xs text-slate-400">Clique em qualquer esfera luminosa no mapa para inspecionar.</p>
            )}
          </div>

          <div className="bg-[#0b101d]/85 backdrop-blur-xl border border-white/15 rounded-2xl p-4 space-y-2.5">
            <h3 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Injetar Novo Neurônio
            </h3>
            <textarea
              value={newContent}
              onChange={(e) => setNewContent(e.target.value)}
              rows={2}
              placeholder="Conhecimento, regra ou hipótese..."
              className="w-full bg-black/40 border border-white/10 rounded-xl p-2.5 text-xs text-slate-200 placeholder-slate-500 focus:outline-none"
            />
            <div className="flex gap-2">
              <select
                value={newType}
                onChange={(e) => setNewType(e.target.value as EpistemicType)}
                className="bg-black/40 border border-white/10 rounded-xl px-2.5 py-1.5 text-xs text-slate-200"
              >
                <option value="FATO">FATO</option>
                <option value="REGRA">REGRA</option>
                <option value="HIPOTESE">HIPÓTESE</option>
                <option value="PREFERENCIA">PREFERÊNCIA</option>
              </select>
              <button
                onClick={handleAddNeuron}
                disabled={!newContent.trim()}
                className="flex-1 flex items-center justify-center gap-1 px-3 py-1.5 rounded-xl bg-sky-600 hover:bg-sky-500 disabled:opacity-40 text-white text-xs font-medium cursor-pointer"
              >
                <Plus className="w-3.5 h-3.5" /> Criar
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
