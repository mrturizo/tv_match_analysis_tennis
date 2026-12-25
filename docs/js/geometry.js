/** Geometría ITF. Origen en el centro de la red; y crece hacia el fondo cercano. */

export const COURT_LENGTH_M = 23.77;
export const DOUBLES_WIDTH_M = 10.97;
export const SINGLES_WIDTH_M = 8.23;
export const SERVICE_LINE_FROM_NET_M = 6.4;

export const HALF_LENGTH_M = COURT_LENGTH_M / 2;
export const HALF_DOUBLES_M = DOUBLES_WIDTH_M / 2;
export const HALF_SINGLES_M = SINGLES_WIDTH_M / 2;

export const OUTER_CORNER_NAMES = [
  "far_doubles_left",
  "far_doubles_right",
  "near_doubles_right",
  "near_doubles_left",
];

export const OUTER_WORLD = [
  [-HALF_DOUBLES_M, -HALF_LENGTH_M],
  [HALF_DOUBLES_M, -HALF_LENGTH_M],
  [HALF_DOUBLES_M, HALF_LENGTH_M],
  [-HALF_DOUBLES_M, HALF_LENGTH_M],
];

export const WORLD_POINTS = [
  [-HALF_DOUBLES_M, -HALF_LENGTH_M],
  [HALF_DOUBLES_M, -HALF_LENGTH_M],
  [-HALF_DOUBLES_M, HALF_LENGTH_M],
  [HALF_DOUBLES_M, HALF_LENGTH_M],
  [-HALF_SINGLES_M, -HALF_LENGTH_M],
  [HALF_SINGLES_M, -HALF_LENGTH_M],
  [-HALF_SINGLES_M, HALF_LENGTH_M],
  [HALF_SINGLES_M, HALF_LENGTH_M],
  [-HALF_SINGLES_M, -SERVICE_LINE_FROM_NET_M],
  [HALF_SINGLES_M, -SERVICE_LINE_FROM_NET_M],
  [-HALF_SINGLES_M, SERVICE_LINE_FROM_NET_M],
  [HALF_SINGLES_M, SERVICE_LINE_FROM_NET_M],
  [0, -SERVICE_LINE_FROM_NET_M],
  [0, SERVICE_LINE_FROM_NET_M],
];

export const COURT_SEGMENTS = [
  [0, 1],
  [2, 3],
  [0, 2],
  [1, 3],
  [4, 6],
  [5, 7],
  [8, 9],
  [10, 11],
  [12, 13],
  [8, 10],
  [9, 11],
];

export const NET_SEGMENT = [
  [-HALF_DOUBLES_M, 0],
  [HALF_DOUBLES_M, 0],
];

export const DEFAULT_THRESHOLDS = {
  safeMarginM: 0.75,
  deepMinDepthM: 6.4,
  shortMaxDepthM: 4.0,
};

export const DEFAULT_MODEL_URL =
  "https://github.com/mrturizo/tv_match_analysis_tennis/releases/latest/download/rfdetr_nano_tennis_ball_fp16.onnx";

export const INPUT_SIZE = 640;
export const IMAGENET_MEAN = [0.485, 0.456, 0.406];
export const IMAGENET_STD = [0.229, 0.224, 0.225];
