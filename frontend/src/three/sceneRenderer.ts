import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Line2 } from 'three/addons/lines/Line2.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';
import { layerRef, linkKey, type LayerCorrelation, type SceneGroup, type SceneInterval, type SceneModel, type SceneSelection } from './sceneData';
import type { projectTrace, SectionTrace } from './sectionTraces';
import type { MetricProfileLayout } from './profileLayout';
import { buildOreBodies, layerVolume, oreLensVolume, type OreStation, type VolumeMesh } from './sceneVolumes';

export type CameraView = 'fit' | 'front' | 'isometric';
export type SceneHover = { text: string; x: number; y: number } | null;
type Pickable = { mesh: THREE.Mesh; selection: SceneSelection; text: string; interval?: SceneInterval };
type SectionObject = THREE.Line | THREE.Mesh;
type CorrelationMesh = { object: SectionObject; text: string; numbers?: readonly string[]; trace?: SectionTrace;
  link?: LayerCorrelation; key?: string; outlineHalo?: Line2 };
type OreMesh = { object: THREE.Mesh; contour: THREE.LineLoop; text: string; category: 'ore' | 'lowOre'; stations: OreStation[] };
type ViewWell = {
  number: string;
  x: number;
  top: number;
  low: number;
  group: THREE.Group;
  layers: THREE.Group;
  water: THREE.Group;
  picks: Pickable[];
  label: HTMLButtonElement;
};

const measure = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 2 });
const isometric = new THREE.Vector3(.37, .22, 1).normalize();
const front = new THREE.Vector3(0, 0, 1);
const sameSelection = (a: SceneSelection | null, b: SceneSelection | null) =>
  a?.number === b?.number && a?.layerIndex === b?.layerIndex;

export const interpretationColors = { proposed: '#53636a', confirmed: '#00766d', traced: '#8f4b12', imageProposal: '#712799' };

export function createBoreholeRenderer(
  host: HTMLDivElement,
  labels: HTMLDivElement,
  onSelect: (selection: SceneSelection | null) => void,
  onTraceSelect: (trace: SectionTrace) => void,
  onLinkSelect: (link: LayerCorrelation) => void,
  onHover: (hover: SceneHover) => void,
  onLost: () => void,
) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
  renderer.setClearColor(0xf1f4f3);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  const canvas = renderer.domElement;
  canvas.setAttribute('aria-hidden', 'true');
  host.append(canvas);

  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, .1, 1000);
  camera.position.copy(isometric).multiplyScalar(180);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = false;
  controls.autoRotateSpeed = .5;
  controls.minPolarAngle = Math.PI / 12;
  controls.maxPolarAngle = Math.PI * .55;
  controls.minZoom = .22;
  controls.maxZoom = 12;
  scene.add(new THREE.HemisphereLight(0xffffff, 0xb5b9ab, 2.45));
  const keyLight = new THREE.DirectionalLight(0xfffaf0, 1.8);
  keyLight.position.set(-36, 90, 62);
  scene.add(keyLight);

  const cylinders = new THREE.CylinderGeometry(1, 1, 1, 30);
  const ring = new THREE.TorusGeometry(1, .075, 8, 40);
  function volumeGeometry(data: VolumeMesh) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(data.positions, 3));
    geometry.setIndex(data.indices);
    geometry.computeVertexNormals();
    return geometry;
  }
  const shaftMaterial = new THREE.MeshStandardMaterial({ color: 0x7d8e88, roughness: .88 });
  const waterMaterial = new THREE.MeshStandardMaterial({ color: 0x197ea9, roughness: .64 });
  const oreMaterial = new THREE.MeshStandardMaterial({ color: 0xd45136, emissive: 0x7e2318,
    emissiveIntensity: .13, roughness: .5, metalness: .08, transparent: true, opacity: .68, depthWrite: false });
  const lowOreMaterial = new THREE.MeshStandardMaterial({ color: 0x6b9950, roughness: .68,
    transparent: true, opacity: .42, depthWrite: false });
  const oreContour = new THREE.LineBasicMaterial({ color: 0x9c3829, transparent: true, opacity: .85, depthWrite: false });
  const lowOreContour = new THREE.LineBasicMaterial({ color: 0x496f36, transparent: true, opacity: .8, depthWrite: false });
  const outlineMaterial = new THREE.MeshBasicMaterial({ color: 0x075c73 });
  const hoverMaterial = new THREE.MeshBasicMaterial({ color: 0x719398 });
  const hitMaterial = new THREE.MeshBasicMaterial({ visible: false });
  const materials = new Map<string, THREE.MeshStandardMaterial>();
  const dashedMaterial = new THREE.LineDashedMaterial({ color: interpretationColors.proposed, dashSize: 1.65, gapSize: 1.1 });
  const confirmedMaterial = new THREE.LineBasicMaterial({ color: interpretationColors.confirmed });
  const proposedVolume = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .91,
    transparent: true, opacity: .48, depthWrite: false, side: THREE.DoubleSide });
  const confirmedVolume = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .91,
    transparent: true, opacity: .78, depthWrite: false, side: THREE.DoubleSide });
  const selectedVolume = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .82,
    emissive: 0x0c4860, emissiveIntensity: .24, transparent: true, opacity: .85, depthWrite: false, side: THREE.DoubleSide });
  const selectedLine = new THREE.LineBasicMaterial({ color: 0x034b8c, depthTest: false });
  const selectedDash = new THREE.LineDashedMaterial({ color: 0x034b8c, dashSize: 1.65, gapSize: 1.1, depthTest: false });
  const traceLine = new THREE.LineBasicMaterial({ color: interpretationColors.traced });
  const traceFill = new THREE.MeshBasicMaterial({ color: 0xf3ab42, side: THREE.DoubleSide,
    transparent: true, opacity: .8, depthWrite: false });
  const selectedFill = new THREE.MeshBasicMaterial({ color: 0x59acd8, side: THREE.DoubleSide,
    transparent: true, opacity: .78, depthWrite: false });
  // Only the annotation stroke is drawn through occluders. The fill stays on the section plane.
  const outlineStyle = { transparent: true, depthTest: false, depthWrite: false, alphaToCoverage: true };
  const bodyEdge = new LineMaterial({ ...outlineStyle, color: interpretationColors.traced, linewidth: 2.8 });
  const selectedBodyEdge = new LineMaterial({ ...outlineStyle, color: 0x034b8c, linewidth: 3.5 });
  const bodyHalo = new LineMaterial({ ...outlineStyle, color: 0xfff9e9, linewidth: 6, opacity: .96 });
  const proposalEdge = new LineMaterial({ ...outlineStyle, color: interpretationColors.imageProposal,
    linewidth: 2.8, dashed: true, dashSize: 1.4, gapSize: .8 });
  const selectedProposalEdge = new LineMaterial({ ...outlineStyle, color: 0x034b8c,
    linewidth: 3.5, dashed: true, dashSize: 1.4, gapSize: .8 });
  const proposalFill = new THREE.MeshBasicMaterial({ color: 0xb874d3, side: THREE.DoubleSide,
    transparent: true, opacity: .28, depthWrite: false });
  const proposalLine = new THREE.LineDashedMaterial({ color: interpretationColors.imageProposal, dashSize: 1.4, gapSize: .8 });
  const root = new THREE.Group();
  scene.add(root);
  let grid: THREE.GridHelper | undefined;
  let wells: ViewWell[] = [];
  let isMetric = false;
  let correlations: CorrelationMesh[] = [];
  let oreBodies: OreMesh[] = [];
  let oreWells: SceneModel['wells'] = [];
  let renderPosition = (x: number) => x;
  let selectedTrace: string | undefined;
  let selectedLink: string | undefined;
  let selection: SceneSelection | null = null;
  let hovered: Pickable | undefined;
  let visibleWellNumbers = new Set<string>() as ReadonlySet<string>;
  let visibleGroups = new Set<SceneGroup>() as ReadonlySet<SceneGroup>;
  let referenceElevation = 0;
  let radius = 2;
  let width = 1;
  let height = 1;
  let extent = 40;
  let activeFrame: number | null = null;
  let lastFrameTime: number | undefined;
  let disposed = false;

  const selectedTop = new THREE.Mesh(ring, outlineMaterial);
  const selectedBottom = new THREE.Mesh(ring, outlineMaterial);
  const hoveredTop = new THREE.Mesh(ring, hoverMaterial);
  const bracketGeometry = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(0, 0, 0), new THREE.Vector3(1, 0, 0),
    new THREE.Vector3(1, 1, 0), new THREE.Vector3(0, 1, 0),
  ]);
  const focusBracket = new THREE.Line(bracketGeometry, new THREE.LineBasicMaterial({
    color: 0x075c73, depthTest: false,
  }));
  focusBracket.visible = false;
  focusBracket.renderOrder = 2;
  const focus = new THREE.Group();
  focus.add(focusBracket);
  scene.add(focus);
  for (const outline of [selectedTop, selectedBottom, hoveredTop]) {
    outline.rotation.x = Math.PI / 2;
    outline.visible = false;
    scene.add(outline);
  }
  const pointer = new THREE.Vector2();
  const projected = new THREE.Vector3();
  const raycaster = new THREE.Raycaster();
  let press: { x: number; y: number; id: number; dragged: boolean } | null = null;

  function layerMaterial(color: string) {
    let material = materials.get(color);
    if (!material) {
      material = new THREE.MeshStandardMaterial({ color, roughness: .86 });
      materials.set(color, material);
    }
    return material;
  }

  function pipe(top: number, bottom: number, thickness: number, material: THREE.Material,
                geometry: THREE.BufferGeometry = cylinders) {
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.y = (top + bottom) / 2;
    mesh.scale.set(thickness, top - bottom, thickness);
    return mesh;
  }

  function clearGrid() {
    if (!grid) return;
    scene.remove(grid);
    grid.geometry.dispose();
    const gridMaterials = Array.isArray(grid.material) ? grid.material : [grid.material];
    for (const material of gridMaterials) material.dispose();
    grid = undefined;
  }

  function clearCorrelations() {
    for (const { object } of correlations) object.geometry.dispose();
    correlations = [];
  }

  function clearOreBodies() {
    for (const { object, contour } of oreBodies) {
      root.remove(object, contour);
      object.geometry.dispose();
      contour.geometry.dispose();
    }
    oreBodies = [];
  }

  function refreshOreBodies() {
    clearOreBodies();
    const visible = oreWells.map(well => visibleWellNumbers.has(well.number) ? well : { ...well, ore: null, lowOre: null });
    for (const body of buildOreBodies(visible)) {
      if (!visibleGroups.has(body.category)) continue;
      const stations = body.stations.map(station => ({ ...station, x: renderPosition(station.x) }));
      const firstIndex = oreWells.findIndex(well => well.number === stations[0].number);
      const lastIndex = oreWells.findIndex(well => well.number === stations[stations.length - 1].number);
      const previous = oreWells[firstIndex - 1], next = oreWells[lastIndex + 1];
      const extension = radius * 3.8;
      const leftExtent = previous ? Math.min(extension, (stations[0].x - renderPosition(previous.x)) * .42) : extension;
      const rightExtent = next ? Math.min(extension, (renderPosition(next.x) - stations[stations.length - 1].x) * .42) : extension;
      const data = oreLensVolume(stations, radius * (body.category === 'ore' ? 1.65 : 1.85),
        leftExtent, rightExtent, referenceElevation);
      if (!data) continue;
      const object = new THREE.Mesh(volumeGeometry(data), body.category === 'ore' ? oreMaterial : lowOreMaterial);
      object.renderOrder = body.category === 'ore' ? 3 : 2;
      const outline = new THREE.BufferGeometry();
      outline.setAttribute('position', new THREE.Float32BufferAttribute(data.outline, 3));
      const contour = new THREE.LineLoop(outline, body.category === 'ore' ? oreContour : lowOreContour);
      contour.renderOrder = 4;
      root.add(object, contour);
      const category = body.category === 'ore' ? 'Верхняя категория по легенде' : 'Нижняя категория по легенде';
      const intervals = stations.map(station => {
        const well = oreWells.find(well => well.number === station.number)!;
        return `№ ${station.number}: ${measure.format(well.mouthElevation - station.topElevation)}–${measure.format(well.mouthElevation - station.bottomElevation)} м`;
      });
      oreBodies.push({ object, contour, category: body.category, stations,
        text: [stations.length > 1 ? 'Предполагаемое связное рудное тело' : 'Предполагаемая рудная линза', category,
          ...intervals, 'Интервалы по таблице; продолжение, выклинивание и ширина условные'].join('\n') });
    }
  }

  function setModel(model: SceneModel, traces: readonly NonNullable<ReturnType<typeof projectTrace>>[],
                    metricLayout: MetricProfileLayout | null) {
    const previousWells = wells;
    const previousMetric = isMetric;
    isMetric = metricLayout !== null;
    clearCorrelations();
    clearOreBodies();
    oreWells = model.wells;
    root.clear();
    labels.replaceChildren();
    clearGrid();
    hovered = undefined;
    canvas.classList.remove('has-pick');
    onHover(null);
    if (!model.wells.length) {
      wells = [];
      positionOutlines();
      schedule();
      return;
    }
    // The scene uses relative coordinates; tooltips and cards use source elevations.
    referenceElevation = Math.max(...model.wells.map(well => well.mouthElevation));
    const minX = Math.min(...model.wells.map(well => well.x));
    const maxX = Math.max(...model.wells.map(well => well.x));
    const firstBottom = Math.min(...model.wells.map(well => Math.min(
      well.mouthElevation, well.bottomElevation ?? well.mouthElevation,
      well.waterElevation ?? well.mouthElevation, ...well.layers.map(layer => layer.bottomElevation),
      well.ore?.bottomElevation ?? well.mouthElevation, well.lowOre?.bottomElevation ?? well.mouthElevation,
    )));
    const heightSpan = Math.max(12, referenceElevation - firstBottom);
    const spacing = THREE.MathUtils.clamp(heightSpan * .24, 8, 35);
    radius = THREE.MathUtils.clamp(spacing * .18, 1.3, 5.2);
    const widthSpan = metricLayout?.span ?? (maxX - minX) * spacing;
    extent = Math.max(18, widthSpan + spacing * 2, heightSpan);
    const renderX = metricLayout?.renderX ?? ((x: number) => (x - (minX + maxX) / 2) * spacing);
    renderPosition = renderX;

    wells = model.wells.map(well => {
      const x = renderX(well.x);
      const mouth = well.mouthElevation - referenceElevation;
      const lowest = Math.min(well.mouthElevation, ...well.layers.map(layer => layer.bottomElevation),
        well.waterElevation ?? well.mouthElevation, well.ore?.bottomElevation ?? well.mouthElevation,
        well.lowOre?.bottomElevation ?? well.mouthElevation, well.bottomElevation ?? well.mouthElevation);
      const low = lowest - referenceElevation;
      const group = new THREE.Group();
      group.position.x = x;
      root.add(group);
      const layers = new THREE.Group();
      const water = new THREE.Group();
      group.add(layers, water);
      const shaftHeight = mouth - low;
      const shaft = pipe(mouth + .04, shaftHeight > 0 ? low : mouth - .36, radius * .13, shaftMaterial);
      group.add(shaft);
      // A wide, non-drawing mesh allows shaft selection even if its intervals are hidden.
      const shaftHit = pipe(mouth + .4, shaftHeight > 0 ? low : mouth - .8, radius * .45, hitMaterial);
      group.add(shaftHit);
      const picks: Pickable[] = [
        { mesh: shaftHit, selection: { number: well.number }, text: 'Скважина ' + well.number },
      ];
      for (const layer of well.layers) {
        const mesh = pipe(layer.topElevation - referenceElevation, layer.bottomElevation - referenceElevation,
          radius, layerMaterial(layer.color));
        layers.add(mesh);
        picks.push({ mesh, selection: { number: well.number, layerIndex: layer.index }, interval: layer,
          text: 'Скважина ' + well.number + ' · слой ' + (layer.index + 1) + '\n' +
            (layer.description || 'Состав не определён') + '\nМощность: ' + measure.format(layer.thickness) + ' м' });
      }

      if (well.waterElevation !== null) {
        const mesh = new THREE.Mesh(ring, waterMaterial);
        mesh.scale.set(radius * 1.04, radius * 1.04, Math.min(radius * 1.04, 4));
        mesh.position.y = well.waterElevation - referenceElevation;
        mesh.rotation.x = Math.PI / 2;
        water.add(mesh);
      }

      const label = document.createElement('button');
      label.type = 'button';
      label.className = 'borehole-scene__well-label';
      label.setAttribute('aria-label', 'Выбрать скважину ' + well.number);
      label.dataset.well = well.number;
      label.textContent = well.number;
      label.hidden = true;
      labels.append(label);
      return { number: well.number, x, top: mouth, low, group, layers, water, picks, label };
    });

    correlations = model.correlations.filter(link => link.status !== 'rejected').flatMap(link => {
      const { leftWell, rightWell, left, right, status } = link;
      const x1 = renderX(leftWell.x);
      const x2 = renderX(rightWell.x);
      const data = layerVolume(left, right, x1, x2, radius * .78, referenceElevation);
      if (!data) return [];
      const geometry = volumeGeometry(data);
      const leftColor = new THREE.Color(left.color), rightColor = new THREE.Color(right.color);
      const colors = [];
      for (let index = 0; index < data.positions.length; index += 3) {
        const color = data.positions[index] === x1 ? leftColor : rightColor;
        colors.push(color.r, color.g, color.b);
      }
      geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
      const flat = geometry.toNonIndexed();
      flat.computeVertexNormals();
      const body = new THREE.Mesh(flat, proposedVolume);
      const edge = new THREE.LineSegments(new THREE.EdgesGeometry(geometry, 20), dashedMaterial);
      edge.computeLineDistances();
      geometry.dispose();
      root.add(body, edge);
      const evidence = { numbers: [leftWell.number, rightWell.number], link,
        key: linkKey(layerRef(leftWell, left), layerRef(rightWell, right)),
        text: `${status === 'confirmed' ? 'Подтверждённый пласт' : 'Предполагаемый пласт'}\n${leftWell.number}, слой ${left.index + 1} ↔ ${rightWell.number}, слой ${right.index + 1}\n` +
          'Границы интерполированы между скважинами; ширина условная' };
      return [{ object: body, ...evidence }, { object: edge, ...evidence }];
    });
    for (const { trace, roof, base } of traces) {
      const path = (points: typeof roof) => points.map(point =>
        new THREE.Vector3(renderX(point.x), point.y - referenceElevation, .06));
      const top = path(roof);
      const bottom = base && path(base);
      const notes = (trace.observations ?? []).map(item => `№ ${item.number}: ${item.status === 'absent' ? 'тело отсутствует' : 'данных нет'}`);
      const origin = trace.imageProposal ? 'Предложение по изображению' : 'Контур с листа';
      const text = [trace.name, `${origin} · нажмите, чтобы открыть исходник`, ...notes].join('\n');
      if (bottom) {
        const outline = [...top, ...bottom.reverse()];
        if (outline[top.length - 1].equals(outline[top.length])) outline.splice(top.length, 1);
        if (outline[0].equals(outline[outline.length - 1])) outline.pop();
        const shape = new THREE.Shape(outline.map(point => new THREE.Vector2(point.x, point.y)));
        const fill = new THREE.Mesh(new THREE.ShapeGeometry(shape), traceFill);
        const outlineGeometry = new LineGeometry().setPositions(
          [...outline, outline[0]].flatMap(point => [point.x, point.y, point.z]),
        );
        const edge = new Line2(outlineGeometry, bodyEdge);
        if (trace.imageProposal) edge.computeLineDistances();
        const halo = new Line2(outlineGeometry, bodyHalo);
        root.add(fill, halo, edge);
        correlations.push({ object: fill, text, trace }, { object: edge, text, trace, outlineHalo: halo });
      } else {
        const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(top), traceLine);
        if (trace.imageProposal) line.computeLineDistances();
        root.add(line);
        correlations.push({ object: line, text, trace });
      }
    }

    if (wells.length) {
      grid = new THREE.GridHelper(extent * 1.65, 16, 0xa2b4ae, 0xc6d3ce);
      grid.position.y = Math.min(...wells.map(well => well.low)) - heightSpan * .07;
      scene.add(grid);
    }
    applyVisibility();
    styleInterpretations();
    if (previousWells.length !== wells.length || wells.some((well, index) => well.number !== previousWells[index].number)) {
      moveCamera('isometric');
    } else if (previousMetric !== isMetric || (isMetric && wells.some((well, index) => well.x !== previousWells[index].x))) {
      moveCamera('fit');
    }
    schedule();
  }

  function styleInterpretations() {
    for (const { object, trace, link, key, outlineHalo } of correlations) {
      if (trace) {
        const active = trace.id === selectedTrace;
        if (outlineHalo) {
          outlineHalo.renderOrder = active ? 12 : 10;
          object.renderOrder = outlineHalo.renderOrder + 1;
        }
        if (trace.imageProposal) {
          object.material = outlineHalo ? (active ? selectedProposalEdge : proposalEdge) :
            object instanceof THREE.Mesh ? (active ? selectedFill : proposalFill) : (active ? selectedDash : proposalLine);
          continue;
        }
        object.material = outlineHalo ? (active ? selectedBodyEdge : bodyEdge) :
          object instanceof THREE.Mesh ? (active ? selectedFill : traceFill) : (active ? selectedLine : traceLine);
      } else {
        const active = key === selectedLink;
        object.material = object instanceof THREE.Mesh ? (active ? selectedVolume : link?.status ? confirmedVolume : proposedVolume) :
          active ? (link?.status ? selectedLine : selectedDash) : (link?.status ? confirmedMaterial : dashedMaterial);
      }
    }
  }

  function applyVisibility() {
    refreshOreBodies();
    for (const correlation of correlations) {
      correlation.object.visible = correlation.trace ? visibleGroups.has('traces') : visibleGroups.has('correlations') &&
        !!correlation.numbers?.every(number => visibleWellNumbers.has(number));
      if (correlation.outlineHalo) correlation.outlineHalo.visible = correlation.object.visible;
    }
    for (const well of wells) {
      well.group.visible = visibleWellNumbers.has(well.number);
      well.layers.visible = visibleGroups.has('layers');
      well.water.visible = visibleGroups.has('water');
    }
    clearHover();
    positionOutlines();
  }

  function positionOutlines() {
    const chosen = wells.find(well => well.number === selection?.number && well.group.visible);
    const band = chosen?.layers.visible
      ? chosen.picks.find(pick => sameSelection(pick.selection, selection))?.interval : undefined;
    const selectedRadius = radius * 1.09;
    selectedTop.visible = Boolean(chosen && (band || selection?.layerIndex === undefined));
    selectedBottom.visible = Boolean(band);
    focusBracket.visible = selectedTop.visible;
    if (chosen) {
      const top = band ? band.topElevation - referenceElevation : chosen.top;
      const bottom = band ? band.bottomElevation - referenceElevation : chosen.low;
      selectedTop.position.set(chosen.x, top, 0);
      selectedTop.scale.set(selectedRadius, selectedRadius, 1.55);
      focus.position.set(chosen.x, bottom, 0);
      focusBracket.position.x = radius * 1.2;
      focusBracket.scale.set(radius * .42, top - bottom, 1);
      if (band) {
        selectedBottom.position.set(chosen.x, band.bottomElevation - referenceElevation, 0);
        selectedBottom.scale.copy(selectedTop.scale);
      }
    }
    hoveredTop.visible = Boolean(hovered && !sameSelection(hovered.selection, selection));
    if (hoveredTop.visible && hovered) {
      const well = wells.find(item => item.number === hovered?.selection.number);
      if (well) {
        hoveredTop.position.set(well.x, hovered.interval ? hovered.interval.topElevation - referenceElevation : well.top, 0);
        hoveredTop.scale.set(radius * 1.06, radius * 1.06, 1.1);
      }
    }
    for (const well of wells) {
      well.label.classList.toggle('is-selected', well === chosen);
      well.label.setAttribute('aria-pressed', String(well === chosen));
      const label = well === chosen && band && selection?.layerIndex !== undefined ?
        `${well.number} · слой ${selection.layerIndex + 1}` : well.number;
      if (well.label.textContent !== label) well.label.textContent = label;
    }
  }

  function moveCamera(view: CameraView) {
    const visible = wells.filter(well => well.group.visible);
    const framed = visible.length ? visible : wells;
    if (!framed.length) return;
    const xMin = Math.min(...framed.map(well => well.x)) - radius * 4;
    const xMax = Math.max(...framed.map(well => well.x)) + radius * 4;
    const yMin = Math.min(...framed.map(well => well.low)) - radius;
    const yMax = Math.max(...framed.map(well => well.top)) + Math.max(5, radius * 3);
    const direction = view === 'fit'
      ? camera.position.clone().sub(controls.target).normalize()
      : view === 'front' ? front : isometric;
    const target = new THREE.Vector3((xMin + xMax) / 2, (yMin + yMax) / 2, 0);
    const distance = Math.max(extent * 2.5, 60);
    camera.position.copy(target).addScaledVector(direction, distance);
    camera.far = distance * 5;
    camera.zoom = 1;
    controls.target.copy(target);
    camera.lookAt(target);
    controls.update();
    camera.updateMatrixWorld();

    let horizontal = 0;
    let vertical = 0;
    for (const x of [xMin, xMax]) for (const y of [yMin, yMax]) for (const z of [-radius * 1.9, radius * 1.9]) {
      projected.set(x, y, z).applyMatrix4(camera.matrixWorldInverse);
      horizontal = Math.max(horizontal, Math.abs(projected.x));
      vertical = Math.max(vertical, Math.abs(projected.y));
    }
    const halfHeight = Math.max(vertical, horizontal * height / width, 6) * 1.15;
    updateProjection(halfHeight);
    schedule();
  }

  function updateProjection(halfHeight = camera.top) {
    camera.top = halfHeight;
    camera.bottom = -halfHeight;
    camera.right = halfHeight * width / height;
    camera.left = -camera.right;
    camera.updateProjectionMatrix();
  }

  function resize() {
    const newWidth = Math.max(host.clientWidth, 1);
    const newHeight = Math.max(host.clientHeight, 1);
    if (newWidth === width && newHeight === height) return;
    width = newWidth;
    height = newHeight;
    renderer.setSize(width, height, false);
    updateProjection();
    schedule();
  }

  function schedule() {
    if (!disposed && activeFrame === null) activeFrame = requestAnimationFrame(render);
  }

  function render(time: number) {
    if (disposed) return;
    if (controls.autoRotate) {
      const seconds = lastFrameTime === undefined ? 0 : Math.min(.05, (time - lastFrameTime) / 1000);
      controls.update(seconds);
      lastFrameTime = time;
    }
    if (focusBracket.visible) {
      camera.updateMatrixWorld();
      const [rightX, , rightZ] = camera.matrixWorld.elements;
      focus.rotation.y = Math.atan2(-rightZ, rightX);
    }
    renderer.render(scene, camera);
    for (const well of wells) {
      projected.set(well.x, well.top + radius * 1.6, 0).project(camera);
      const visible = well.group.visible && Math.abs(projected.x) < 1 && Math.abs(projected.y) < 1 &&
        Math.abs(projected.z) < 1;
      well.label.hidden = !visible;
      if (visible) {
        const left = (projected.x + 1) * width / 2;
        const top = (1 - projected.y) * height / 2;
        well.label.style.transform = 'translate(' + left + 'px, ' + top + 'px) translate(-50%, -50%)';
      }
    }
    activeFrame = null;
    if (controls.autoRotate) schedule();
  }

  function pickAt(event: PointerEvent): Pickable | undefined {
    const bounds = canvas.getBoundingClientRect();
    const x = (event.clientX - bounds.left) / bounds.width;
    const y = (event.clientY - bounds.top) / bounds.height;
    if (!Number.isFinite(x + y)) return undefined;
    pointer.set(x * 2 - 1, 1 - y * 2);
    raycaster.setFromCamera(pointer, camera);
    const candidates = wells.flatMap(well => !well.group.visible ? [] :
      well.picks.filter(pick => pick.mesh.parent?.visible));
    const hits = raycaster.intersectObjects(candidates.map(pick => pick.mesh), false);
    return candidates.find(pick => pick.mesh === hits[0]?.object);
  }

  function oreAtPointer() {
    const hits = raycaster.intersectObjects(oreBodies.map(item => item.object), false);
    const hit = hits[0], body = oreBodies.find(item => item.object === hit?.object);
    if (!body) return undefined;
    const station = body.stations.reduce((nearest, current) =>
      Math.abs(current.x - hit.point.x) < Math.abs(nearest.x - hit.point.x) ? current : nearest);
    return { ...body, selection: { number: station.number } };
  }

  function correlationAtPointer() {
    const visible = correlations.filter(item => item.object.visible);
    raycaster.params.Line!.threshold = .55;
    const hits = raycaster.intersectObjects(visible.map(item => item.object), false);
    const matches = hits.map(hit => visible.find(item => item.object === hit.object));
    return matches.find(item => item?.trace) ?? matches[0];
  }

  function clearHover() {
    onHover(null);
    canvas.classList.remove('has-pick');
    if (!hovered) return;
    hovered = undefined;
    positionOutlines();
    schedule();
  }
  function pointerDown(event: PointerEvent) {
    press = { x: event.clientX, y: event.clientY, id: event.pointerId, dragged: false };
    clearHover();
  }
  function pointerMove(event: PointerEvent) {
    if (press) {
      if (Math.hypot(event.clientX - press.x, event.clientY - press.y) > 5) press.dragged = true;
      return;
    }
    const hit = pickAt(event);
    if (!hit) {
      clearHover();
      const correlation = correlationAtPointer();
      const interpretation = correlation?.trace ? correlation : oreAtPointer() ?? correlation;
      canvas.classList.toggle('has-pick', !!interpretation);
      const bounds = host.getBoundingClientRect();
      onHover(interpretation ? { text: interpretation.text, x: event.clientX - bounds.left, y: event.clientY - bounds.top } : null);
      return;
    }
    if (hovered !== hit) {
      hovered = hit;
      canvas.classList.add('has-pick');
      positionOutlines();
      schedule();
    }
    const bounds = host.getBoundingClientRect();
    onHover({ text: hit.text, x: event.clientX - bounds.left, y: event.clientY - bounds.top });
  }
  function pointerUp(event: PointerEvent) {
    const start = press;
    press = null;
    if (!start || start.id !== event.pointerId || start.dragged ||
        Math.hypot(event.clientX - start.x, event.clientY - start.y) > 5 || event.button !== 0) return;
    const hit = pickAt(event);
    const correlation = hit ? undefined : correlationAtPointer();
    if (correlation?.trace) {
      onTraceSelect(correlation.trace);
      return;
    }
    const ore = hit ? undefined : oreAtPointer();
    if (ore) { onSelect(ore.selection); return; }
    if (correlation?.link) { onLinkSelect(correlation.link); return; }
    onSelect(hit?.selection ?? (selection ? { number: selection.number } : null));
  }
  function pointerCancel() {
    press = null;
    clearHover();
  }
  function selectWellLabel(event: MouseEvent) {
    if (!(event.target instanceof HTMLButtonElement)) return;
    const number = event.target.dataset.well;
    if (number !== undefined) onSelect({ number });
  }
  function contextLost(event: Event) {
    event.preventDefault();
    onLost();
  }
  function dropHoverForCamera() {
    clearHover();
    schedule();
  }
  canvas.addEventListener('pointerdown', pointerDown);
  canvas.addEventListener('pointermove', pointerMove);
  canvas.addEventListener('pointerup', pointerUp);
  canvas.addEventListener('pointercancel', pointerCancel);
  canvas.addEventListener('pointerleave', clearHover);
  canvas.addEventListener('webglcontextlost', contextLost);
  labels.addEventListener('click', selectWellLabel);
  controls.addEventListener('change', schedule);
  controls.addEventListener('start', dropHoverForCamera);
  const observer = new ResizeObserver(resize);
  observer.observe(host);
  resize();

  return {
    setModel,
    setInterpretationSelection(trace?: string, link?: string) {
      selectedTrace = trace;
      selectedLink = link;
      styleInterpretations();
      schedule();
    },
    moveCamera,
    setVisibility(numbers: ReadonlySet<string>, groups: ReadonlySet<SceneGroup>) {
      visibleWellNumbers = numbers;
      visibleGroups = groups;
      applyVisibility();
      schedule();
    },
    setSelection(value: SceneSelection | null) {
      selection = value;
      positionOutlines();
      schedule();
    },
    setAutoRotate(active: boolean) {
      controls.autoRotate = active;
      lastFrameTime = undefined;
      schedule();
    },
    dispose() {
      disposed = true;
      if (activeFrame !== null) cancelAnimationFrame(activeFrame);
      observer.disconnect();
      controls.removeEventListener('change', schedule);
      controls.removeEventListener('start', dropHoverForCamera);
      controls.dispose();
      canvas.removeEventListener('pointerdown', pointerDown);
      canvas.removeEventListener('pointermove', pointerMove);
      canvas.removeEventListener('pointerup', pointerUp);
      canvas.removeEventListener('pointercancel', pointerCancel);
      canvas.removeEventListener('pointerleave', clearHover);
      canvas.removeEventListener('webglcontextlost', contextLost);
      labels.removeEventListener('click', selectWellLabel);
      clearGrid();
      clearCorrelations();
      clearOreBodies();
      root.clear();
      for (const material of [...materials.values(), dashedMaterial, confirmedMaterial, selectedLine, selectedDash,
        traceLine, traceFill, selectedFill, bodyEdge, selectedBodyEdge, bodyHalo,
        proposalEdge, selectedProposalEdge, proposalFill, proposalLine,
        proposedVolume, confirmedVolume, selectedVolume, shaftMaterial, waterMaterial, oreMaterial, lowOreMaterial, oreContour, lowOreContour,
        outlineMaterial, hoverMaterial, hitMaterial, focusBracket.material]) material.dispose();
      for (const geometry of [cylinders, ring, bracketGeometry]) geometry.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      canvas.remove();
      labels.replaceChildren();
    },
  };
}
