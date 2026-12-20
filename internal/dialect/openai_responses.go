package dialect

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strings"

	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
)

const (
	openAIResponsesPath        = "/v1/responses"
	openAIResponsesCompactPath = "/v1/responses/compact"
)

type OpenAIResponses struct{}

var (
	_ Dialect               = (*OpenAIResponses)(nil)
	_ ModelRewriter         = (*OpenAIResponses)(nil)
	_ StreamEventClassifier = (*OpenAIResponses)(nil)
)

func NewOpenAIResponses() *OpenAIResponses {
	return &OpenAIResponses{}
}

func (d *OpenAIResponses) Protocol() protocol.Protocol {
	return protocol.OpenAIResponses
}

func (d *OpenAIResponses) InspectRequest(req *ParsedRequest) (RequestMetadata, error) {
	if req == nil {
		return RequestMetadata{}, fmt.Errorf("parsed request is required")
	}
	if req.Path == "/v1/alpha/search" {
		return inspectCodexSearchRequest(req)
	}

	metadata := RequestMetadata{}
	if len(req.Body) > 0 {
		// compact 与 input_tokens 也能引用历史响应，必须和 create 走同一套归属校验。
		operation := responsesOperation(req)
		parsePreviousResponseID := operation == execution.OperationResponsesCreate ||
			operation == execution.OperationResponsesCompact ||
			operation == execution.OperationResponsesInputTokens
		parsed, err := inspectJSONRequestFields(req.Body, false, parsePreviousResponseID)
		if err != nil {
			return RequestMetadata{}, fmt.Errorf("decode %s request: %w", d.Protocol(), err)
		}
		metadata = parsed
		if req.Method == http.MethodPost && req.Path == openAIResponsesPath {
			metadata.PromptCacheKey = inspectPromptCacheKey(req.Body)
			metadata.AdvisorModels, err = inspectAdvisorModels(req.Body)
			if err != nil {
				return RequestMetadata{}, fmt.Errorf("decode %s request: %w", d.Protocol(), err)
			}
		}
	}
	if req.Method == http.MethodGet {
		stream, present, err := inspectResponsesStreamQuery(req.RawQuery)
		if err != nil {
			return RequestMetadata{}, err
		}
		if present {
			metadata.Stream = stream
		}
	}
	metadata.ObserveUsage = req.Method == http.MethodPost &&
		(req.Path == openAIResponsesPath || req.Path == openAIResponsesCompactPath)
	if len(req.Body) > 0 {
		if metadata.PreviousResponseID == "" {
			metadata.AffinityPrefix = inspectPromptAffinityPrefix(d.Protocol(), req.Body)
		}
		pricingMode, diagnostics, err := openAIRequestPricing(req.Body)
		if err != nil {
			return RequestMetadata{}, fmt.Errorf("inspect %s request pricing: %w", d.Protocol(), err)
		}
		metadata.PricingMode = pricingMode
		metadata.UsageDiagnostics = diagnostics
		metadata.Reasoning = inspectOpenAIResponsesReasoning(req.Body)
	}
	metadata.Operation, metadata.RouteRequirement, metadata.ResponsesStorePreference =
		responsesExecutionMetadata(req)
	if metadata.Operation != execution.OperationResponsesCreate &&
		metadata.Operation != execution.OperationResponsesCompact &&
		metadata.Operation != execution.OperationResponsesInputTokens {
		if resource, found := strings.CutPrefix(req.Path, openAIResponsesPath+"/"); found {
			// 扩展方法和资源子路径也必须校验首段 ID，不能通过透传绕过归属检查。
			metadata.ResponseResourceID, _, _ = strings.Cut(resource, "/")
			if metadata.ResponseResourceID == "" {
				return RequestMetadata{}, fmt.Errorf("response resource ID is required")
			}
		}
	}
	if len(metadata.AdvisorModels) > 0 {
		// advisor 用量只能从原生响应的轮次明细读取，转换路由会丢失。
		metadata.RouteRequirement = execution.RouteRequirementNative
	}
	return metadata, nil
}

func inspectCodexSearchRequest(req *ParsedRequest) (RequestMetadata, error) {
	metadata, err := inspectJSONRequestFields(req.Body, true, false)
	if err != nil {
		return RequestMetadata{}, err
	}
	if req.Method != http.MethodPost || metadata.Stream {
		return RequestMetadata{}, fmt.Errorf("Codex search requires a non-streaming POST")
	}
	var fields struct {
		ID string `json:"id"`
	}
	if err := json.Unmarshal(req.Body, &fields); err != nil || fields.ID == "" {
		return RequestMetadata{}, fmt.Errorf("Codex search id must be a non-empty string")
	}
	metadata.Operation = execution.OperationWebSearch
	metadata.RouteRequirement = execution.RouteRequirementNative
	metadata.AffinityPrefix = []byte("codex-search\x00" + fields.ID)
	return metadata, nil
}

func inspectResponsesStreamQuery(rawQuery string) (bool, bool, error) {
	values, err := url.ParseQuery(rawQuery)
	if err != nil {
		return false, false, fmt.Errorf("decode Responses query: %w", err)
	}
	streamValues, exists := values["stream"]
	if !exists {
		return false, false, nil
	}
	if len(streamValues) != 1 {
		return false, false, fmt.Errorf("stream query parameter must be unique")
	}
	switch streamValues[0] {
	case "true":
		return true, true, nil
	case "false":
		return false, true, nil
	default:
		return false, false, fmt.Errorf("stream query parameter must be true or false")
	}
}

func (*OpenAIResponses) RequiresTerminalEvent() bool {
	return true
}

func (*OpenAIResponses) ClassifyStreamEvent(
	event StreamEvent,
) (StreamEventClassification, error) {
	var object map[string]json.RawMessage
	if err := json.Unmarshal(event.Payload, &object); err != nil || object == nil {
		return StreamEventClassification{}, fmt.Errorf(
			"decode OpenAI Responses stream event",
		)
	}

	payloadType := ""
	if raw, exists := object["type"]; exists {
		if err := json.Unmarshal(raw, &payloadType); err != nil ||
			payloadType == "" {
			return StreamEventClassification{}, fmt.Errorf(
				"decode OpenAI Responses stream event type",
			)
		}
	}
	if event.Name != "" && payloadType != "" && event.Name != payloadType {
		return StreamEventClassification{}, fmt.Errorf(
			"OpenAI Responses stream event name %q conflicts with payload type %q",
			event.Name,
			payloadType,
		)
	}

	eventType := event.Name
	if eventType == "" {
		eventType = payloadType
	}
	switch eventType {
	case "response.completed":
		return StreamEventClassification{
			Disposition: StreamEventCompleted,
		}, nil
	case "response.incomplete":
		return StreamEventClassification{
			Disposition: StreamEventIncomplete,
		}, nil
	case "response.failed", "error":
		return StreamEventClassification{
			Disposition: StreamEventFailed,
		}, nil
	}

	if raw, exists := object["error"]; exists {
		value := bytes.TrimSpace(raw)
		if len(value) > 0 && !bytes.Equal(value, []byte("null")) {
			return StreamEventClassification{
				Disposition: StreamEventFailed,
			}, nil
		}
	}
	preamble := false
	kind := "unknown_event"
	switch eventType {
	case "":
		kind = "unnamed_event"
	case "response.created", "response.in_progress", "response.queued":
		var response struct {
			Output []json.RawMessage `json:"output"`
		}
		preamble = !producedContentValue(object["response"]) || (json.Unmarshal(object["response"], &response) == nil && len(response.Output) == 0)
		kind = "snapshot"
	case "response.output_item.added", "response.output_item.done":
		var item struct {
			Type      string          `json:"type"`
			Encrypted json.RawMessage `json:"encrypted_content"`
		}
		kind = "item"
		if json.Unmarshal(object["item"], &item) == nil {
			switch item.Type {
			case "reasoning", "message":
				preamble = !producedContentValue(item.Encrypted) && !responsesItemProducedContent(object["item"])
			case "function_call", "custom_tool_call", "web_search_call", "file_search_call", "computer_call", "mcp_call":
				kind = "tool"
			}
		}
	case "response.content_part.added", "response.reasoning_summary_part.added",
		"response.content_part.done", "response.reasoning_summary_part.done":
		part := outputObject(object["part"])
		added := strings.HasSuffix(eventType, ".added")
		switch outputString(part["type"]) {
		case "output_text":
			preamble = ((added && part["text"] == nil) || blankResponseText(part["text"])) &&
				!anyProducedContentValue(part["refusal"], part["annotations"])
		case "summary_text", "reasoning_text":
			preamble = (added || bytes.Equal(part["text"], []byte(`""`))) &&
				!anyProducedContentValue(part["text"], part["refusal"], part["annotations"])
		case "refusal":
			preamble = added && !anyProducedContentValue(part["text"], part["refusal"], part["annotations"])
		}
		kind = "part"
	case "response.output_text.delta", "response.output_text.done":
		raw := object["delta"]
		kind = "invalid_text"
		if eventType == "response.output_text.done" {
			raw = object["text"]
		}
		if len(raw) > 0 && raw[0] == '"' {
			kind = "text"
			preamble = blankResponseText(raw) && !producedContentValue(object["annotations"])
		}
	case "response.reasoning_text.delta", "response.reasoning_summary_text.delta":
		preamble = bytes.Equal(bytes.TrimSpace(object["delta"]), []byte(`""`))
		kind = "reasoning"
	case "response.reasoning_signature.delta", "response.reasoning_signature.done":
		kind = "reasoning_signature"
	case "response.reasoning_text.done", "response.reasoning_summary_text.done":
		kind = "reasoning"
		preamble = bytes.Equal(object["text"], []byte(`""`))
	case "response.refusal.delta", "response.refusal.done":
		kind = "refusal"
	case "response.output_text.annotation.added":
		kind = "annotation"
	case "response.function_call_arguments.delta", "response.function_call_arguments.done",
		"response.custom_tool_call_input.delta", "response.custom_tool_call_input.done",
		"response.code_interpreter_call_code.delta", "response.code_interpreter_call_code.done":
		kind = "tool"
	case "ping", "keepalive":
		kind = "keepalive_payload"
		preamble = !anyProducedContentValue(object["delta"], object["item"], object["response"], object["text"], object["content"])
	default:
		// Only emit fixed labels; extension names can contain private data.
		switch {
		case strings.HasSuffix(eventType, ".delta"):
			kind = "unknown_delta"
		case strings.HasSuffix(eventType, ".done"):
			kind = "unknown_done"
		case strings.HasPrefix(eventType, "response."):
			kind = "unknown_response"
		}
	}
	if preamble {
		kind = "preamble"
	}
	return StreamEventClassification{Disposition: StreamEventContinue, OutputKind: kind}, nil
}

// Inspect decoded text only; forwarded events retain their original whitespace.
func blankResponseText(raw json.RawMessage) bool {
	return len(raw) > 0 && raw[0] == '"' && strings.TrimSpace(outputString(raw)) == ""
}
