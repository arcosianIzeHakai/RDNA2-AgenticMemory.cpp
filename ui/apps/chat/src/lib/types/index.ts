/**
 * Unified exports for all type definitions
 * Import types from '#lib/types/index.ts' for cleaner imports
 */

// API types
export type {
	ApiChatMessageContentPart,
	ApiContextSizeError,
	ApiErrorResponse,
	ApiChatMessageData,
	ApiModelStatus,
	ApiModelDataEntry,
	ApiModelLoadStage,
	ApiModelsSseProgress,
	ApiModelsSseData,
	ApiModelsSseDownloadProgressData,
	ApiModelsSseDownloadFailedData,
	ApiModelsSseEvent,
	ApiModelsDownloadRequest,
	ApiModelsDownloadResponse,
	ApiModelDetails,
	ApiLlamaCppServerProps,
	ApiChatCompletionRequest,
	ApiChatCompletionToolCallFunctionDelta,
	ApiChatCompletionToolCallDelta,
	ApiChatCompletionToolCall,
	ApiChatCompletionStreamChunk,
	ApiChatCompletionResponse,
	ApiProcessingState,
	ApiModelsLoadResponse,
	ApiModelsListResponse,
	ApiModelsUnloadResponse,
	AudioInputFormat,
	ApiStreamSession
} from './api';

// Runtime control-surface types (/v1/runtime)
export type {
	ApiRuntimeFeature,
	ApiRuntimeLogEntry,
	ApiRuntimeLogsResponse,
	ApiWhiflashConversation,
	CpuModelFile,
	CpuModelSlot,
	CpuModelsSnapshot,
	CpuModelStatus,
	RuntimeCheckpointSummary,
	RuntimeOp,
	RuntimeValueRow
} from './runtime';

// HuggingFace types
export type {
	HfCatalogBuild,
	HfCatalogEntry,
	HfCatalogSize,
	HfModelCardData,
	HfModelDetailInfo,
	HfModelGguf,
	HfModelInfo,
	HfModelSearchParams,
	HfMmprojEncoders,
	HfModelSibling,
	HfModelSiblingRef
} from './huggingface';

// Chat types
export type {
	AttachmentMenuItem,
	ChatUploadedFile,
	ChatUploadedVoice,
	ChatAttachmentDisplayItem,
	ChatMessageSiblingInfo,
	ChatMessageActions,
	ChatMessageActionsContext,
	ChatMessageDeletionInfo,
	ChatMessageEditContext,
	ChatMessageEditState,
	ChatMessageEditActions,
	ChatMessageAssistantEditActions,
	ChatFormActionsContext,
	ChatMessagePromptProgress,
	ChatMessageTimings,
	ChatMessageAgenticTimings,
	ChatMessageCompactionTimings,
	ChatMessageAgenticTurnStats,
	ChatMessageToolCallTiming,
	ChatStreamCallbacks,
	ErrorDialogState,
	LiveProcessingStats,
	LiveGenerationStats,
	AttachmentDisplayItemsOptions,
	FileProcessingResult,
	FileMentionEntry,
	ChatFormCommand,
	ChatCommandsOptions
} from './chat.d';

// Database types
export type {
	McpServerOverride,
	DatabaseConversation,
	DatabaseMessageExtraAudioFile,
	DatabaseMessageExtraVideoFile,
	DatabaseMessageExtraImageFile,
	DatabaseMessageExtraLegacyContext,
	DatabaseMessageExtraMcpPrompt,
	DatabaseMessageExtraMcpResource,
	DatabaseMessageExtraPdfFile,
	DatabaseMessageExtraTextFile,
	DatabaseMessageExtra,
	DatabaseMessage,
	ExportedConversation,
	ExportedConversations
} from './database';

// Model types
export type {
	ModelCapabilities,
	ModelModalities,
	ModelOption,
	ModelDownloadEntry,
	ModelDownloadFileProgress,
	ModelDownloadFilesProgress,
	ModelLoadProgress,
	ModelSidecarBadge,
	ModalityCapabilities
} from './models';

// Models discover types
export type {
	ModelBitDepthRow,
	ModelCompanionDraft,
	ModelDownloadEntryState,
	ModelQuantChip,
	ModelSelectableFile
} from './models-discover';

// Settings types
export type {
	SettingsConfigValue,
	SettingsFieldConfig,
	SettingsChatServiceOptions,
	SettingsConfigType,
	SettingsExportType,
	ParameterValue,
	ParameterRecord,
	ParameterInfo,
	SyncableParameter,
	SettingsEntry,
	SettingsSectionTitle,
	SettingsSectionEntry,
	SettingsSection,
	SettingsTarget
} from './settings';

// Common types
export type {
	KeyValuePair,
	BinaryDetectionOptions,
	ClipboardTextAttachment,
	ClipboardMcpPromptAttachment,
	ClipboardAttachment,
	ParsedClipboardContent
} from './common';

// MCP server settings
export type { MCPServerDisplayInfo, MCPServerSettingsEntry } from './mcp';

// Group types
export type { Group } from './groups';

// Search result types
export type { SearchResult } from './search';

// Glob search types (working-directory / mention pickers)
export type {
	GlobEntry,
	GlobSearchArgs,
	GlobSearchResult,
	GlobEntryResult,
	GlobSearchChildOptions,
	GlobSearchChildResult
} from './glob';

// Agentic types
export type {
	AgenticConfig,
	AgenticToolCallPayload,
	AgenticMessage,
	AgenticAssistantMessage,
	AgenticSession,
	AgenticFlowCallbacks,
	AgenticFlowOptions,
	AgenticFlowParams,
	AgenticFlowResult,
	SteeringMessage,
	PendingPermissionRequest,
	AgenticSection,
	ToolResultLine,
	ContinueIntent
} from './agentic';

// Navigation types
export type { DesktopIconStripItem, MenuAction } from './navigation';

// Tools types
export type {
	BackgroundTask,
	BackgroundTaskLog,
	BackgroundTaskOutput,
	BackgroundTasksEvent,
	EditFileEdit,
	EditFileMeta,
	EditFileTitleMeta,
	OpenAIToolDefinition,
	ServerToolInfo,
	ToolEntry,
	ToolGroup,
	ToolExecutionResult,
	ToolUiEntry,
	WriteFileMeta,
	WriteFileTitleMeta
} from './tools';

// Reasoning
export type { ReasoningEffortLevel } from './reasoning';

// Splash
export type { SplashDimensions } from './splash';

// Argus missions and the Round Table board
export type {
	ArgusActionResult,
	ArgusConsultResult,
	ArgusContextSource,
	ArgusSubjectKind,
	BoardCriterionVerdict,
	BoardMemberTake,
	BoardReview,
	DoDCriterion,
	DoDTask,
	InvocationActor,
	Mission,
	MissionBackgroundTask,
	MissionBudgets,
	MissionDetail,
	MissionDraft,
	MissionDraftMode,
	MissionDriveRound,
	MissionMember,
	MissionNode,
	MissionRoundTable,
	MissionState,
	MissionStatus,
	MissionStep,
	MissionSuggestion,
	MissionTaskState,
	MissionTreeUsage
} from './missions';
