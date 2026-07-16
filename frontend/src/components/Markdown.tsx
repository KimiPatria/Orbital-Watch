import type { ReactNode } from "react";

function inline(text: string): ReactNode[] {
  const parts = text.split(/(\*\*[^*]+\*\*)/g);
  return parts.map((part, i) =>
    part.startsWith("**") && part.endsWith("**")
      ? <b key={i}>{part.slice(2, -2)}</b>
      : <span key={i}>{part}</span>
  );
}

/** Minimal renderer for the headers/bold/bullet-list/paragraph subset of
 * markdown used by briefing memos (template and LLM-generated alike). */
export function Markdown({ text }: { text: string }) {
  const lines = text.trim().split("\n");
  const blocks: ReactNode[] = [];
  let list: string[] = [];

  const flushList = () => {
    if (list.length) {
      blocks.push(
        <ul key={`ul-${blocks.length}`}>
          {list.map((item, i) => <li key={i}>{inline(item)}</li>)}
        </ul>
      );
      list = [];
    }
  };

  let para: string[] = [];
  const flushPara = () => {
    if (para.length) {
      blocks.push(<p key={`p-${blocks.length}`}>{inline(para.join(" "))}</p>);
      para = [];
    }
  };

  for (const raw of lines) {
    const line = raw.trim();
    if (!line) {
      flushList();
      flushPara();
      continue;
    }
    const heading = /^(#{1,3})\s+(.*)$/.exec(line);
    const bullet = /^[-*]\s+(.*)$/.exec(line);
    if (heading) {
      flushList();
      flushPara();
      const level = heading[1].length;
      const content = inline(heading[2]);
      blocks.push(
        level === 1 ? <h1 key={blocks.length}>{content}</h1>
        : level === 2 ? <h2 key={blocks.length}>{content}</h2>
        : <h3 key={blocks.length}>{content}</h3>
      );
    } else if (bullet) {
      flushPara();
      list.push(bullet[1]);
    } else {
      flushList();
      para.push(line);
    }
  }
  flushList();
  flushPara();

  return <div className="briefing-md">{blocks}</div>;
}
