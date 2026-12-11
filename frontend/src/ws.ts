import { useEffect, useRef, useState } from "react";
import { STATIC } from "./api";

export interface PipelineEvent {
  stage: string;
  message: string;
  at: string | null;
  error?: boolean;
  [k: string]: unknown;
}

/** Live pipeline status over the backend WebSocket, with auto-reconnect. */
export function usePipelineStatus(): PipelineEvent | null {
  const [event, setEvent] = useState<PipelineEvent | null>(null);
  const retry = useRef(0);

  useEffect(() => {
    if (STATIC) return; // the public snapshot has no pipeline to listen to
    let ws: WebSocket | null = null;
    let closed = false;
    let timer: number | undefined;

    const connect = () => {
      const proto = location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${proto}://${location.host}/ws`);
      ws.onmessage = (msg) => {
        try {
          setEvent(JSON.parse(msg.data));
        } catch {
          /* ignore malformed frames */
        }
      };
      ws.onopen = () => (retry.current = 0);
      ws.onclose = () => {
        if (closed) return;
        const delay = Math.min(15000, 1000 * 2 ** retry.current++);
        timer = window.setTimeout(connect, delay);
      };
    };
    connect();
    return () => {
      closed = true;
      window.clearTimeout(timer);
      ws?.close();
    };
  }, []);

  return event;
}
