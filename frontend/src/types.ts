export interface Speaker {
  id: string;
  name: string;
  desc?: string;
  is_custom?: boolean;
}

export interface ModelVersion {
  id: string;
  label: string;
  kind: "base" | "full" | "lora" | "checkpoint";
  description?: string;
  online?: boolean;
  loaded?: boolean;
  gpu?: string | null;
  speakers?: Speaker[];
}

export interface EngineCapabilities {
  control_instruction: boolean;
  prompt_transcript: boolean;
  reference_audio: boolean;
  speaker_selection: boolean;
  seed: boolean;
  streaming?: boolean;
  inference_timesteps?: boolean;
  default_inference_timesteps?: number;
  /** 舊版後端沒有這個欄位；華語服務或沒有對照表時為 false，原因在下一欄。 */
  taigi_convert?: boolean;
  taigi_convert_unavailable_reason?: string | null;
}

export interface Engine {
  id: string;
  label: string;
  family: "minicpm" | "barbet" | string;
  description: string;
  online: boolean;
  capabilities: EngineCapabilities;
  models: ModelVersion[];
}

export const REFERENCE_AUDIO_LANGUAGE_LABELS = {
  "nan-TW": "台語",
  "zh-TW": "普通話",
} as const;

export type ReferenceAudioLanguage =
  keyof typeof REFERENCE_AUDIO_LANGUAGE_LABELS;

export interface ReferenceAudioPreset {
  id: string;
  label: string;
  description: string;
  language: ReferenceAudioLanguage;
  /** 內建參考音的逐字稿。未上傳自訂音檔時後端會自動帶入，使用者不必自己填。 */
  prompt_text: string;
}

export interface Catalog {
  engines: Engine[];
  reference_presets: ReferenceAudioPreset[];
  default_reference_preset_id: string;
}

export interface SynthesisRequest {
  engineId: string;
  modelId: string;
  text: string;
  controlInstruction: string;
  promptText: string;
  referencePresetId: string;
  speakerId: string;
  cfgValue: number;
  // 未指定時不送出該欄位，由後端沿用部署預設（見 routes/interactive.py）。
  inferenceTimesteps?: number;
  speed: number;
  normalize: boolean;
  denoise: boolean;
  taigiConvert: boolean;
  /** 醫院問答用語；只在 taigiConvert 打開時有效。 */
  taigiHospital: boolean;
  seed?: number;
  referenceAudio?: File;
}

/** unavailable＝打開了轉換但這台不能轉，照原文念。 */
export type TaigiConvertStatus = "applied" | "unavailable";

export interface SynthesisResult {
  blob: Blob;
  historyId: string;
  durationLabel?: string;
  engineId: string;
  modelId: string;
  seed?: number;
  taigiText?: string;
  taigiStatus?: TaigiConvertStatus;
}

export interface HistoryItem {
  id: string;
  text: string;
  /** 打開台文轉換時，實際送進模型的文字；沒打開就沒有這個欄位。 */
  taigiText?: string;
  taigiStatus?: TaigiConvertStatus;
  engineId: string;
  engineLabel: string;
  modelId: string;
  modelLabel: string;
  referenceLabel: string;
  speakerLabel?: string;
  seed?: number;
  cfgValue: number;
  inferenceTimesteps: number;
  // 早於語速功能的紀錄沒有這個欄位，故為選填。
  speed?: number;
  normalize: boolean;
  denoise: boolean;
  promptText?: string;
  controlInstruction?: string;
  createdAt: Date;
  audioUrl: string;
  durationLabel?: string;
}

export type ModelTrainingMethod =
  | "full-finetune"
  | "lora"
  | "bluemagpie-pretrained"
  | "bluemagpie-tslm"
  | "bluemagpie-tslm-avg"
  | "bluemagpie-full"
  | "bluemagpie-bridge"
  | (string & {});

export interface ModelRegistryEntry {
  name: string;
  method: ModelTrainingMethod;
  arch: string;
  train_data: string;
  val_set: string;
  val_loss?: number;
  best_epoch?: number;
  best_step?: number;
  lr?: string;
  effective_batch?: number;
  size_gb?: number;
  lora_r?: number;
  note?: string;
}

export interface ModelRegistry {
  _val_sets: Record<string, string>;
  models: ModelRegistryEntry[];
}
