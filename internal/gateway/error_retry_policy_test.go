package gateway

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"gpt-load/internal/channel"
	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
)

func TestAnthropicPrechargeFailureRetriesWithoutCredentialPenalty(t *testing.T) {
	for _, errorType := range []string{"", "invalid_request_error"} {
		t.Run("type="+errorType, func(t *testing.T) {
			var mu sync.Mutex
			var credentials []string
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				key := r.Header.Get("X-Api-Key")
				mu.Lock()
				credentials = append(credentials, key)
				mu.Unlock()
				w.Header().Set("Content-Type", "application/json")
				if key == "sk-one" {
					w.WriteHeader(http.StatusForbidden)
					_, _ = fmt.Fprintf(w, `{"type":"error","error":{"type":%q,"message":"预扣费额度失败，余额 0.10，需要预扣 0.20"}}`, errorType)
					return
				}
				_, _ = w.Write([]byte(`{"id":"msg_test","type":"message","role":"assistant","model":"model-a","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`))
			}))
			defer upstream.Close()
			engine, registry := newDialectGatewayEngine(t, protocol.Anthropic, "model-a", dialect.NewSet(dialect.NewAnthropic()),
				dialectGatewayGroup{id: 1, name: "precharge", upstreamURL: upstream.URL, apiKeys: []string{"sk-one", "sk-two"}},
			)
			request := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(`{"model":"model-a","max_tokens":1,"messages":[{"role":"user","content":"hello"}]}`))
			request.Header.Set("Authorization", "Bearer gl-client")
			response := httptest.NewRecorder()
			engine.ServeHTTP(response, request)
			mu.Lock()
			defer mu.Unlock()
			if response.Code != http.StatusOK || fmt.Sprint(credentials) != "[sk-one sk-two]" {
				t.Fatalf("response=%d attempts=%v body=%s", response.Code, credentials, response.Body.String())
			}
			if candidates := registry.CollectCredentialCandidates([]uint{1}, nil, time.Now()); len(candidates) != 2 {
				t.Fatalf("available credentials=%d, want both", len(candidates))
			}
			entries, err := registry.SnapshotGroupCredentialEntriesExact(1, []uint{1, 2})
			if err != nil {
				t.Fatal(err)
			}
			for _, entry := range entries {
				if entry.FailureCount != 0 || entry.Blacklisted || !entry.CooldownUntil.IsZero() || len(entry.ModelCooldowns) != 0 {
					t.Fatalf("credential %d unexpectedly penalized", entry.ID)
				}
			}
		})
	}
}

func TestUnknownResponsesCancellationFailureDoesNotSwitchCredential(t *testing.T) {
	var attempts atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if attempts.Add(1) == 1 {
			w.WriteHeader(http.StatusForbidden)
			_, _ = fmt.Fprint(w, `{"error":{"message":"resource rejected"}}`)
			return
		}
		_, _ = fmt.Fprint(w, `{"id":"resp_1","status":"cancelled"}`)
	}))
	defer upstream.Close()
	handler, engine, _ := newContinuationFixture(t, newTestExecutionForwarder(t))
	setContinuationChannel(t, handler, channel.OpenAI, upstream.URL)
	recordResponseOwnership(t, handler, 1, 1, "resp_1")
	request := httptest.NewRequest(http.MethodPost, "/v1/responses/resp_1/cancel", strings.NewReader("{}"))
	request.Header.Set("Authorization", "Bearer gl-client")
	response := httptest.NewRecorder()
	engine.ServeHTTP(response, request)
	if response.Code != http.StatusForbidden || attempts.Load() != 1 || !strings.Contains(response.Body.String(), "resource rejected") {
		t.Fatalf("status=%d attempts=%d body=%s", response.Code, attempts.Load(), response.Body.String())
	}
}

func TestUnknownErrorRetryRecordsAttemptsAndHonorsBudget(t *testing.T) {
	for _, retryCount := range []int{0, 1} {
		t.Run(fmt.Sprintf("retries=%d", retryCount), func(t *testing.T) {
			failure := completeScriptedUpstreamResult(UpstreamResult{
				StatusCode: http.StatusForbidden, RequestWritten: true,
				Body: []byte(`{"error":{"message":"unclassified upstream rejection"}}`),
			})
			forwarder := &scriptedForwarder{results: []UpstreamResult{failure, successfulAffinityResult()}}
			handler, manager, _ := newHandlerForTest(t, forwarder, "sk-one", "sk-two")
			manager.Current().Settings.RetryCount = retryCount
			sink := &recordingRequestLogSink{}
			handler.requestLogSink = sink
			engine := newAffinityTestEngine(t, handler)
			request := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4o","messages":[]}`))
			request.Header.Set("Authorization", "Bearer gl-client")
			response := httptest.NewRecorder()
			engine.ServeHTTP(response, request)
			events := sink.snapshot()
			if len(events) != 1 || len(events[0].Attempts) != retryCount+1 || len(forwarder.inputs) != retryCount+1 {
				t.Fatalf("attempts=%d events=%#v", len(forwarder.inputs), events)
			}
			first := events[0].Attempts[0]
			if first.RetryDirective != "next_candidate" || first.Effect != "none" ||
				first.WillRetry != (retryCount > 0) || first.FailureCategory != "ambiguous" {
				t.Fatalf("first attempt=%#v", first)
			}
			if retryCount == 0 && (response.Code != http.StatusForbidden || response.Body.String() != string(failure.Body)) {
				t.Fatalf("terminal response=%d %s", response.Code, response.Body.String())
			}
			if retryCount > 0 && (response.Code != http.StatusOK || forwarder.inputs[0].APIKey == forwarder.inputs[1].APIKey) {
				t.Fatalf("retry did not switch credential: status=%d", response.Code)
			}
		})
	}
}

func TestUnknownFirstStreamErrorRetriesBeforeOutput(t *testing.T) {
	var mu sync.Mutex
	var attempts []string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		key := r.Header.Get("Authorization")
		mu.Lock()
		attempts = append(attempts, key)
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		if key == "Bearer sk-one" {
			_, _ = fmt.Fprint(w, "data: "+`{"error":{"type":"new_provider_error","code":"unrecognized_condition","message":"first candidate failed"}}`+"\n\n")
			return
		}
		_, _ = fmt.Fprint(w, "data: "+`{"id":"test","object":"chat.completion.chunk","model":"model-a","choices":[{"index":0,"delta":{"content":"recovered"},"finish_reason":"stop"}]}`+"\n\ndata: [DONE]\n\n")
	}))
	defer upstream.Close()
	engine, _ := newDialectGatewayEngine(t, protocol.OpenAICompletions, "model-a", dialect.NewSet(dialect.NewOpenAI()),
		dialectGatewayGroup{id: 1, name: "stream-retry", upstreamURL: upstream.URL, apiKeys: []string{"sk-one", "sk-two"}},
	)
	request := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"model-a","stream":true,"messages":[]}`))
	request.Header.Set("Authorization", "Bearer gl-client")
	response := httptest.NewRecorder()
	engine.ServeHTTP(response, request)
	mu.Lock()
	defer mu.Unlock()
	if response.Code != http.StatusOK || fmt.Sprint(attempts) != "[Bearer sk-one Bearer sk-two]" ||
		!strings.Contains(response.Body.String(), "recovered") || strings.Contains(response.Body.String(), "unrecognized_condition") {
		t.Fatalf("status=%d attempts=%v body=%s", response.Code, attempts, response.Body.String())
	}
}

func TestSub2APIResponsesRetryAfterPreamble(t *testing.T) {
	const created = `data: {"type":"response.created","response":{"id":"resp_first","object":"response","output":[]}}` + "\n\n"
	const failed = "event: response.failed\n" + `data: {"type":"response.failed","response":{"id":"resp_first","status":"failed","error":{"message":"Upstream request failed"}}}` + "\n\n"
	const completed = `data: {"type":"response.completed","response":{"id":"resp_second","object":"response","status":"completed","output":[]}}` + "\n\n"
	for _, test := range []struct {
		name     string
		extra    string
		noBudget bool
		retry    bool
		reason   string
	}{
		{name: "setup only", retry: true},
		{name: "reasoning placeholder", extra: `data: {"type":"response.output_item.added","item":{"type":"reasoning","summary":[]}}` + "\n\n", retry: true},
		{name: "empty summary part", extra: `data: {"type":"response.reasoning_summary_part.added","part":{"type":"summary_text","text":""}}` + "\n\n", retry: true},
		{name: "empty content part", extra: `data: {"type":"response.content_part.added","part":{"type":"output_text","text":""}}` + "\n\n", retry: true},
		{name: "empty delta", extra: `data: {"type":"response.output_text.delta","delta":""}` + "\n\n", retry: true},
		{name: "reasoning signature", extra: `data: {"type":"response.reasoning_signature.delta","delta":"opaque"}` + "\n\n", reason: "reasoning_signature"},
		{name: "empty text done", extra: `data: {"type":"response.output_text.done","text":""}` + "\n\n", retry: true},
		{name: "blank text done", extra: `data: {"type":"response.output_text.done","text":" \n\t"}` + "\n\n", retry: true},
		{name: "empty summary done", extra: `data: {"type":"response.reasoning_summary_text.done","text":""}` + "\n\n", retry: true},
		{name: "empty part done", extra: `data: {"type":"response.content_part.done","part":{"type":"output_text","text":""}}` + "\n\n", retry: true},
		{name: "empty tool delta", extra: `data: {"type":"response.function_call_arguments.delta","delta":""}` + "\n\n", reason: "tool"},
		{name: "tool done", extra: `data: {"type":"response.function_call_arguments.done","arguments":"{}"}` + "\n\n", reason: "tool"},
		{name: "filled text done", extra: `data: {"type":"response.output_text.done","text":"answer"}` + "\n\n", reason: "text"},
		{name: "filled part done", extra: `data: {"type":"response.content_part.done","part":{"type":"output_text","text":"answer"}}` + "\n\n", reason: "part"},
		{name: "unknown part done", extra: `data: {"type":"response.content_part.done","part":{"type":"audio","audio":"opaque"}}` + "\n\n", reason: "part"},
		{name: "refusal", extra: `data: {"type":"response.refusal.done","refusal":"no"}` + "\n\n", reason: "refusal"},
		{name: "leading whitespace", extra: `data: {"type":"response.output_text.delta","delta":" "}` + "\n\n" + `data: {"type":"response.output_text.delta","delta":"\r\n\t\u3000"}` + "\n\n", retry: true},
		{name: "indented text", extra: `data: {"type":"response.output_text.delta","delta":"  x"}` + "\n\n", reason: "text"},
		{name: "non-string delta", extra: `data: {"type":"response.output_text.delta","delta":null}` + "\n\n", reason: "invalid_text"},
		{name: "keepalives", extra: strings.Repeat(": ping\n\n"+`data: {"type":"ping"}`+"\n\n", 12), retry: true},
		{name: "text", extra: `data: {"type":"response.output_text.delta","delta":"partial"}` + "\n\n", reason: "text"},
		{name: "reasoning", extra: `data: {"type":"response.reasoning_summary_text.delta","delta":"partial"}` + "\n\n", reason: "reasoning"},
		{name: "filled part", extra: `data: {"type":"response.content_part.added","part":{"type":"output_text","text":"hi"}}` + "\n\n", reason: "part"},
		{name: "tool", extra: `data: {"type":"response.output_item.added","item":{"type":"function_call","name":"lookup"}}` + "\n\n", reason: "tool"},
		{name: "unknown event", extra: `data: {"type":"response.future_event"}` + "\n\n", reason: "unknown_response"},
		{name: "unknown delta", extra: `data: {"type":"private_extension.delta","delta":"answer"}` + "\n\n", reason: "unknown_delta"},
		{name: "unknown done", extra: `data: {"type":"private_extension.done"}` + "\n\n", reason: "unknown_done"},
		{name: "unnamed event", extra: `data: {"value":"opaque"}` + "\n\n", reason: "unnamed_event"},
		{name: "no retry budget", noBudget: true, reason: "no_retry_budget"},
	} {
		t.Run(test.name, func(t *testing.T) {
			var calls atomic.Int32
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				if calls.Add(1) == 1 {
					_, _ = fmt.Fprint(w, created)
					w.(http.Flusher).Flush()
					_, _ = fmt.Fprint(w, test.extra+failed)
					return
				}
				_, _ = fmt.Fprint(w, completed)
			}))
			defer upstream.Close()
			handler, engine, logs := newContinuationFixture(t, newTestExecutionForwarder(t))
			setContinuationChannel(t, handler, channel.Sub2API, upstream.URL)
			handler.manager.Current().Settings.RetryCount = 1
			if test.noBudget {
				handler.manager.Current().Settings.RetryCount = 0
			}
			response := serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"hello","stream":true,"store":false}`, http.StatusOK)
			wantCalls, wantBody := int32(1), created+test.extra+failed
			if test.retry {
				wantCalls, wantBody = 2, completed
			}
			if calls.Load() != wantCalls || response.Body.String() != wantBody {
				t.Fatalf("calls=%d body=%q, want %d %q", calls.Load(), response.Body.String(), wantCalls, wantBody)
			}
			events := logs.snapshot()
			if len(events) != 1 || len(events[0].Attempts) != int(wantCalls) {
				t.Fatalf("unexpected attempt log: %+v", events)
			}
			first := events[0].Attempts[0]
			if !test.retry && (!strings.HasPrefix(first.ErrorSummary, "[commit="+test.reason+"]") || events[0].ErrorSummary != first.ErrorSummary) {
				t.Fatalf("unexpected commit diagnostic: %q / %q", first.ErrorSummary, events[0].ErrorSummary)
			}
			if first.Committed == test.retry || first.WillRetry != test.retry ||
				(test.retry && (first.RetryDirective != "next_candidate" || first.CredentialID == events[0].Attempts[1].CredentialID)) {
				t.Fatalf("unexpected retry decision: %+v", events[0].Attempts)
			}
		})
	}
	t.Run("conversation", func(t *testing.T) {
		const body = `{"model":"gpt-4o","input":"hello","stream":true,"store":false,"conversation":"conv_1"}`
		if streamRetryEligible(dialect.RequestMetadata{Operation: execution.OperationResponsesCreate}, []byte(body)) {
			t.Fatal("conversation must not be replayed")
		}
		forwarder := &scriptedForwarder{}
		handler, engine, _ := newContinuationFixture(t, forwarder)
		setContinuationChannel(t, handler, channel.Sub2API, "https://relay.example")
		serveContinuation(t, engine, "gl-client", body, http.StatusServiceUnavailable)
		if len(forwarder.streamInputs) != 0 {
			t.Fatal("unsupported conversation reached the upstream")
		}
	})
}

func TestSub2APICommittedHTTP2FailureDoesNotReachClientBeforeRecovery(t *testing.T) {
	const created = `data: {"type":"response.created","response":{"id":"resp_first","object":"response","output":[]}}` + "\n\n"
	const partial = `data: {"type":"response.output_text.delta","delta":"partial"}` + "\n\n"
	const failed = "event: error\n" + `data: {"type":"error","error":{"message":"Upstream HTTP/2 stream failed"}}` + "\n\n"
	const completed = `data: {"type":"response.completed","response":{"id":"resp_second","object":"response","status":"completed","output":[]}}` + "\n\n"
	var calls atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		if calls.Add(1) == 1 {
			_, _ = fmt.Fprint(w, created+partial)
			w.(http.Flusher).Flush()
			_, _ = fmt.Fprint(w, failed)
			return
		}
		_, _ = fmt.Fprint(w, completed)
	}))
	defer upstream.Close()
	handler, engine, logs := newContinuationFixture(t, newTestExecutionForwarder(t))
	setContinuationChannel(t, handler, channel.Sub2API, upstream.URL)
	handler.manager.Current().Settings.RetryCount = 0
	response := serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"hello","stream":true,"store":false}`, http.StatusOK)
	if calls.Load() != 2 || response.Body.String() != created+partial+completed {
		t.Fatalf("calls=%d, response=%q", calls.Load(), response.Body.String())
	}
	events := logs.snapshot()
	if len(events) != 1 || len(events[0].Attempts) != 2 || !events[0].Attempts[0].Committed ||
		!events[0].Attempts[0].WillRetry || !strings.Contains(events[0].Attempts[0].ErrorSummary, "force_retry=append_after_http2") {
		t.Fatalf("unexpected recovery decision: %+v", events)
	}
}

func TestSub2APIHTTP2RecoveryRetriesGenericFailureOnNextCandidate(t *testing.T) {
	const created = `data: {"type":"response.created","response":{"id":"resp_first","object":"response","output":[]}}` + "\n\n"
	const partial = `data: {"type":"response.output_text.delta","delta":"partial"}` + "\n\n"
	const http2Failed = "event: error\n" + `data: {"type":"error","message":"Upstream HTTP/2 stream failed"}` + "\n\n"
	const genericFailed = "event: error\n" + `data: {"type":"error","message":"Upstream request failed"}` + "\n\n"
	const completed = `data: {"type":"response.completed","response":{"id":"resp_final","object":"response","status":"completed","output":[]}}` + "\n\n"
	var calls atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		switch calls.Add(1) {
		case 1:
			_, _ = fmt.Fprint(w, created+partial+http2Failed)
		case 2:
			_, _ = fmt.Fprint(w, genericFailed)
		default:
			_, _ = fmt.Fprint(w, completed)
		}
	}))
	defer upstream.Close()
	handler, engine, logs := newContinuationFixtureWithKeys(t, newTestExecutionForwarder(t), "sk-one", "sk-two", "sk-three")
	setContinuationChannel(t, handler, channel.Sub2API, upstream.URL, 3)
	handler.manager.Current().Settings.RetryCount = 0
	response := serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"hello","stream":true,"store":false}`, http.StatusOK)
	wantBody := created + partial + completed
	if calls.Load() != 3 || response.Body.String() != wantBody {
		t.Fatalf("calls=%d response=%q, want %q", calls.Load(), response.Body.String(), wantBody)
	}
	events := logs.snapshot()
	if len(events) != 1 || len(events[0].Attempts) != 3 ||
		!strings.Contains(events[0].Attempts[0].ErrorSummary, "force_retry=append_after_http2") ||
		!events[0].Attempts[1].WillRetry || events[0].Attempts[1].Committed {
		t.Fatalf("unexpected recovery attempt chain: %+v", events)
	}
}

func TestSub2APIHTTP2RecoveryExhaustionFinishesWithSSEError(t *testing.T) {
	const created = `data: {"type":"response.created","response":{"id":"resp_first","object":"response","output":[]}}` + "\n\n"
	const partial = `data: {"type":"response.output_text.delta","delta":"partial"}` + "\n\n"
	const http2Failed = "event: error\n" + `data: {"type":"error","message":"Upstream HTTP/2 stream failed"}` + "\n\n"
	const genericFailed = "event: error\n" + `data: {"type":"error","message":"Upstream request failed"}` + "\n\n"
	var calls atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		if calls.Add(1) == 1 {
			_, _ = fmt.Fprint(w, created+partial+http2Failed)
			return
		}
		_, _ = fmt.Fprint(w, genericFailed)
	}))
	defer upstream.Close()
	handler, engine, _ := newContinuationFixture(t, newTestExecutionForwarder(t))
	setContinuationChannel(t, handler, channel.Sub2API, upstream.URL)
	handler.manager.Current().Settings.RetryCount = 0
	response := serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"hello","stream":true,"store":false}`, http.StatusOK)
	if calls.Load() != 2 || response.Body.String() != created+partial+genericFailed {
		t.Fatalf("calls=%d response=%q", calls.Load(), response.Body.String())
	}
	if strings.Contains(response.Body.String(), `"code":"upstream_protocol_error"`) {
		t.Fatalf("recovery wrote a second JSON response to the committed stream: %q", response.Body.String())
	}
}

func TestSub2APIHTTP2RecoveryAfterItemFailureDoesNotUseRetryCount(t *testing.T) {
	const created = `data: {"type":"response.created","response":{"id":"resp_first","object":"response","output":[]}}` + "\n\n"
	const item = `data: {"type":"response.output_item.added","item":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"partial"}]}}` + "\n\n"
	const failed = "event: error\n" + `data: {"type":"error","message":"Upstream request failed"}` + "\n\n"
	const completed = `data: {"type":"response.completed","response":{"id":"resp_second","object":"response","status":"completed","output":[]}}` + "\n\n"
	var calls atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		if calls.Add(1) == 1 {
			_, _ = fmt.Fprint(w, created+item+failed)
			return
		}
		_, _ = fmt.Fprint(w, completed)
	}))
	defer upstream.Close()
	handler, engine, logs := newContinuationFixture(t, newTestExecutionForwarder(t))
	setContinuationChannel(t, handler, channel.Sub2API, upstream.URL)
	handler.manager.Current().Settings.RetryCount = 0
	response := serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"hello","stream":true,"store":false}`, http.StatusOK)
	if calls.Load() != 2 || response.Body.String() != created+item+completed {
		t.Fatalf("calls=%d response=%q", calls.Load(), response.Body.String())
	}
	events := logs.snapshot()
	if len(events) != 1 || len(events[0].Attempts) != 2 ||
		!strings.Contains(events[0].Attempts[0].ErrorSummary, "force_retry=append_after_item") {
		t.Fatalf("item-triggered recovery was not recorded: %+v", events)
	}
}

func TestConvertedStreamHTTPErrorRetriesBeforeOutput(t *testing.T) {
	for _, test := range []struct {
		name         string
		status       int
		partial      bool
		wantAttempts string
	}{
		{name: "server error skips failed group", status: 503, wantAttempts: "sk-one,sk-next"},
		{name: "unknown rejection switches credential", status: 403, wantAttempts: "sk-one,sk-two"},
		{name: "server error after output stops", status: 503, partial: true, wantAttempts: "sk-one"},
	} {
		t.Run(test.name, func(t *testing.T) {
			var mu sync.Mutex
			var attempts []string
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/v1beta/models/model-a:streamGenerateContent" {
					t.Errorf("upstream path = %s", r.URL.Path)
				}
				key := r.Header.Get("X-Goog-Api-Key")
				mu.Lock()
				attempts = append(attempts, key)
				mu.Unlock()
				w.Header().Set("Content-Type", "text/event-stream")
				if key == "sk-one" {
					if test.partial {
						_, _ = fmt.Fprint(w, "data: "+`{"candidates":[{"content":{"parts":[{"text":"partial"}],"role":"model"},"index":0}],"modelVersion":"model-a","responseId":"resp_1"}`+"\n\n")
					}
					_, _ = fmt.Fprintf(w, "data: {\"error\":{\"code\":%d,\"message\":\"first candidate failed\"}}\n\n", test.status)
					return
				}
				_, _ = fmt.Fprint(w, "data: "+`{"candidates":[{"content":{"parts":[{"text":"recovered"}],"role":"model"},"finishReason":"STOP","index":0}],"modelVersion":"model-a","responseId":"resp_2","usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1,"totalTokenCount":2}}`+"\n\n")
			}))
			defer upstream.Close()
			params, err := json.Marshal(map[string]string{"base_url": upstream.URL + "/v1beta"})
			if err != nil {
				t.Fatal(err)
			}
			engine, _ := newDialectGatewayEngine(t, protocol.Anthropic, "model-a", dialect.NewSet(dialect.NewAnthropic()),
				dialectGatewayGroup{id: 1, name: "first", channelID: channel.Gemini, params: params, apiKeys: []string{"sk-one", "sk-two"}},
				dialectGatewayGroup{id: 2, name: "backup", channelID: channel.Gemini, params: params, apiKeys: []string{"sk-next"}},
			)
			request := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(`{"model":"model-a","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hello"}]}`))
			request.Header.Set("Authorization", "Bearer gl-client")
			response := httptest.NewRecorder()
			engine.ServeHTTP(response, request)
			mu.Lock()
			defer mu.Unlock()
			if strings.Join(attempts, ",") != test.wantAttempts {
				t.Fatalf("attempts=%v, want %s; status=%d body=%s", attempts, test.wantAttempts, response.Code, response.Body.String())
			}
			body := response.Body.String()
			if test.partial {
				if !strings.Contains(body, "partial") || strings.Contains(body, "recovered") {
					t.Fatalf("committed stream response=%s", body)
				}
			} else if response.Code != http.StatusOK || !strings.Contains(body, "recovered") || strings.Contains(body, "first candidate failed") {
				t.Fatalf("retry response=%d %s", response.Code, body)
			}
		})
	}
}
