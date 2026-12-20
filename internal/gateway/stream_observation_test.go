package gateway

import (
	"bytes"
	"context"
	"errors"
	"testing"

	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	"gpt-load/internal/httplifecycle"
	"gpt-load/internal/protocol"
)

func TestSSEObservationRejectsEventAboveImagesLimit(t *testing.T) {
	limit := execution.SSEEventLimit(protocol.OpenAIImages)
	buffer := newSSEEventObservationBuffer(
		limit,
		func(dialect.StreamEvent, bool) (bool, bool, error) { return false, false, nil },
	)
	_, _, err := buffer.push(bytes.Repeat([]byte{'x'}, limit+1))
	if !errors.Is(err, errSSEEventTooLarge) {
		t.Fatalf("push() error = %v, want %v", err, errSSEEventTooLarge)
	}
}

func TestSSEObservationDefersCompleteTerminalErrorFrame(t *testing.T) {
	const frame = "event: error\r\n" + `data: {"type":"error"}` + "\r\n\r\n"
	buffer := newSSEEventObservationBuffer(1024, func(dialect.StreamEvent, bool) (bool, bool, error) {
		return true, true, nil
	})
	buffer.deferErrors = true
	for _, chunk := range []string{frame[:17], frame[17:]} {
		forwarded, terminal, err := buffer.push([]byte(chunk))
		if err != nil || terminal || len(forwarded) != 0 {
			t.Fatalf("forwarded=%q terminal=%v err=%v", forwarded, terminal, err)
		}
	}
	if got := string(buffer.deferredErrors); got != frame {
		t.Fatalf("deferred frame = %q, want exact frame %q", got, frame)
	}
}

func TestPrioritizeStreamObservationIdentifiesServerShutdown(t *testing.T) {
	requestContext, cancel := context.WithCancelCause(context.Background())
	cancel(httplifecycle.ErrServerShutdown)

	observation := prioritizeStreamObservation(
		requestContext,
		context.Canceled,
		StreamObservation{},
	)
	if observation.EndReason != StreamEndServerShutdown ||
		streamErrorCode(observation.EndReason) != "server_shutdown" ||
		observation.ErrorSummary != fixedErrorSummary("server_shutdown") {
		t.Fatalf("shutdown observation = %#v", observation)
	}
}
