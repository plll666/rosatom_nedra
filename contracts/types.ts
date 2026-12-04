// Generated from openapi.json by contracts/generate_types.py. Do not edit manually.

export type Point = [number, number];

export type BBox = [number, number, number, number];

export type Evidence = {
  image_id: string;
  bbox: BBox | null;
  point: Point | null;
  method: string;
  raw_text: string | null;
  inferred: boolean;
};

export type NumberField = {
  id: string;
  value: number | null;
  status: "ok" | "needs_review" | "missing" | "corrected";
  confidence: number | null;
  editable: boolean;
  evidence: (Evidence)[];
};

export type StringField = {
  id: string;
  value: string | null;
  status: "ok" | "needs_review" | "missing" | "corrected";
  confidence: number | null;
  editable: boolean;
  evidence: (Evidence)[];
};

export type Image = {
  id: string;
  page_number: number;
  width: number;
  height: number;
  preview_url: string;
  preview_width: number;
  preview_height: number;
};

export type Anchor = {
  point_px: Point;
  elevation_m: number;
};

export type Profile = {
  id: string;
  image_id: string;
  name: string;
  roi_bbox: BBox;
};

export type Project = {
  id: string;
  revision: number;
  name: string;
  status: "importing" | "ready" | "failed";
  source_name: string;
  images: (Image)[];
  profiles: (Profile)[];
  latest_result_id: string | null;
  created_at: string;
};

export type ErrorDetail = {
  path: string | null;
  message: string;
};

export type ApiError = {
  error: {
  code: string;
  message: string;
  details: (ErrorDetail)[];
  current_revision: number | null;
  request_id: string | null;
};
};

export type Job = {
  id: string;
  project_id: string;
  kind: "import" | "process" | "recompute";
  status: "queued" | "running" | "succeeded" | "failed";
  stage: "import" | "layout" | "wells" | "ocr" | "calibration" | "boundaries" | "lithology" | "ore" | "validation" | "done";
  progress: number | null;
  result_id: string | null;
  result_revision: number | null;
  error: ApiError | null;
  created_at: string;
  finished_at: string | null;
};

export type ImportResponse = {
  project_id: string;
  job: Job;
};

export type ProcessRequest = {
  expected_project_revision: number;
  profile_ids: (string)[];
};

export type ProfileInput = {
  expected_project_revision: number;
  image_id: string;
  name: string;
  roi_bbox: BBox;
};

export type RevisionRequest = {
  expected_revision: number;
};

export type Calibration = {
  profile_id: string;
  status: "ok" | "needs_review" | "missing" | "corrected";
  vertical_offset_m: number | null;
  vertical_m_per_px: number | null;
  horizontal_m_per_px: number | null;
  anchors: (Anchor)[];
};

export type Layer = {
  id: string;
  top_point_px: Point | null;
  bottom_point_px: Point | null;
  top_depth_m: NumberField;
  bottom_depth_m: NumberField;
  top_elevation_m: NumberField;
  bottom_elevation_m: NumberField;
  lithology_code: StringField;
  lithology_description: StringField;
};

export type OreInterval = {
  id: string;
  top_point_px: Point | null;
  bottom_point_px: Point | null;
  top_depth_m: NumberField;
  bottom_depth_m: NumberField;
  top_elevation_m: NumberField;
  bottom_elevation_m: NumberField;
  grade_class: GradeField;
};

export type Well = {
  id: string;
  profile_id: string;
  image_id: string;
  axis: (Point)[];
  number: StringField;
  collar_elevation_m: NumberField;
  total_depth_m: NumberField;
  bottom_elevation_m: NumberField;
  water_depth_m: NumberField;
  water_elevation_m: NumberField;
  position: {
  x_m: number | null;
  y_m: number | null;
  crs: "local";
};
  layers_status: "processed" | "partial" | "not_processed";
  ore_status: "processed" | "partial" | "not_processed";
  layers: (Layer)[];
  ore_intervals: (OreInterval)[];
};

export type Issue = {
  id: string;
  severity: "info" | "warning" | "error";
  code: string;
  message: string;
  target_id: string;
};

export type Result = {
  schema_version: "1.0.0";
  id: string;
  project_id: string;
  revision: number;
  view: "automatic" | "effective";
  calculation_status: "ready" | "stale";
  created_at: string;
  profiles: (Profile)[];
  calibrations: (Calibration)[];
  wells: (Well)[];
  issues: (Issue)[];
};

export type SetField = {
  op: "set_field";
  field_id: string;
  value: string | number | null;
};

export type ConfirmField = {
  op: "confirm_field";
  field_id: string;
};

export type SetWellAxis = {
  op: "set_well_axis";
  well_id: string;
  points: (Point)[];
};

export type SetLayerBoundary = {
  op: "set_layer_boundary";
  layer_id: string;
  edge: "top" | "bottom";
  point_px: Point;
};

export type SetCalibration = {
  op: "set_calibration";
  profile_id: string;
  anchors: (Anchor)[];
  horizontal_m_per_px: number | null;
};

export type Correction = SetField | ConfirmField | SetWellAxis | SetLayerBoundary | SetCalibration;

export type CorrectionsRequest = {
  expected_revision: number;
  operations: (Correction)[];
};

export type Health = {
  api_version: "1.0.0";
  app_version: string;
  mode: "web" | "desktop";
  ready: boolean;
  max_upload_bytes: number;
  ocr_available: boolean;
};

export type GradeField = {
  id: string;
  value: "lt_0_01_percent" | "gte_0_01_percent" | null;
  status: "ok" | "needs_review" | "missing" | "corrected";
  confidence: number | null;
  editable: boolean;
  evidence: (Evidence)[];
};
