export type SelectedImage = {
  file: File;
  previewUrl: string;
};

export type Detection = {
  label: string;
  raw_label?: string | null;
  canonical_label?: string | null;
  display_label?: string | null;
  score: number;
  box: number[];
};

export type CornerEvidence = {
  geometry_confidence: 'high' | 'low';
  mask_quality_status?: string | null;
  convex_corner_count: number;
  valid_corner_count: number;
  sharp_corner_count: number;
  rounded_corner_count: number;
  sharp_corners: { x: number; y: number }[];
};

export type Corner = {
  x: number;
  y: number;
  angle_degrees?: number | null;
  convexity: string;
  roundness_estimate?: number | null;
  geometry_status: string;
  status: string;
  reasons: string[];
};

export type Furniture = Detection & {
  mask_quality?: {
    status: string;
    reasons: string[];
    metrics: Record<string, unknown>;
  } | null;
  corners: Corner[];
};

export type Risk = Detection & {
  rule_id?: string | null;
  risk_type?: string | null;
  corner_evidence?: CornerEvidence | null;
  risk_level?: string | null;
  risk_score?: number | null;
  reason?: string | null;
  recommendation?: string | null;
  target_group?: string | null;
};

export type AnalysisResponse = {
  image_name: string;
  image_path?: string | null;
  detection_count: number;
  detections: Detection[];
  risk_count?: number | null;
  risks: Risk[];
  furniture_count?: number | null;
  furniture?: Furniture[];
  result_image_path: string;
  result_image_url?: string | null;
  risk_analysis_path?: string | null;
  boxed_image_path?: string | null;
};

export type AnalysisErrorCode =
  | 'NO_IMAGE_SELECTED'
  | 'API_NOT_CONFIGURED'
  | 'UNSUPPORTED_IMAGE'
  | 'BACKEND_UNREACHABLE'
  | 'BACKEND_4XX'
  | 'BACKEND_5XX'
  | 'MALFORMED_RESPONSE'
  | 'RESULT_IMAGE_UNAVAILABLE';

export type AnalysisError = {
  code: AnalysisErrorCode;
  message: string;
};

export type AnalysisStatus = 'idle' | 'ready' | 'loading' | 'success' | 'error';
