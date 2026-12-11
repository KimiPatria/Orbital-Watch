import { Button, Classes, MenuItem, useHotkeys } from "@blueprintjs/core";
import { Omnibar, type ItemRenderer } from "@blueprintjs/select";
import "@blueprintjs/select/lib/css/blueprint-select.css";
import { useMemo, useState } from "react";
import { select, useGlobe } from "./store";

interface Hit { norad: number; name: string; type: string; watched: boolean }

const MAX = 40;

/** Find any catalogued object by name or NORAD number. */
export function Search() {
  const catalog = useGlobe((s) => s.catalog);
  const watchlist = useGlobe((s) => s.watchlist);
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const close = () => { setOpen(false); setQuery(""); };
  useHotkeys(useMemo(() => [{
    combo: "mod+k", global: true, label: "Find an object", preventDefault: true, allowInInput: true,
    onKeyDown: () => { setQuery(""); setOpen((o) => !o); },
  }], []));

  const items = useMemo<Hit[]>(() => {
    if (!catalog) return [];
    const watched = new Set(watchlist.map((w) => w.norad_id));
    return catalog.norad
      .map((norad, i) => ({ norad, name: catalog.name[i], type: catalog.type[i], watched: watched.has(norad) }))
      .sort((a, b) => Number(b.watched) - Number(a.watched));
  }, [catalog, watchlist]);

  const render: ItemRenderer<Hit> = (h, { handleClick, handleFocus, modifiers, ref }) => !modifiers.matchesPredicate ? null : (
    <MenuItem key={h.norad} ref={ref} roleStructure="listoption" active={modifiers.active}
      icon={h.watched ? "eye-open" : "satellite"} text={h.name} label={`${h.norad} · ${h.type}`}
      onClick={handleClick} onFocus={handleFocus} />
  );

  return (
    <>
      <Button size="small" variant="outlined" icon="search" text="Find an object" className="find-object"
        endIcon={<kbd>Ctrl K</kbd>} onClick={() => setOpen(true)} disabled={!catalog} />
      <Omnibar<Hit> isOpen={open} onClose={close} items={items}
        query={query} onQueryChange={setQuery}
        // rendered in a portal, outside the app's dark theme root
        overlayProps={{ className: Classes.DARK }}
        noResults={<MenuItem disabled roleStructure="listoption" text="No object matches" />}
        itemListPredicate={(q, all) => {
          const s = q.trim().toLowerCase();
          const out: Hit[] = [];
          for (const h of all) {
            if (!s || h.name.toLowerCase().includes(s) || String(h.norad).startsWith(s)) out.push(h);
            if (out.length === MAX) break;
          }
          return out;
        }}
        itemRenderer={render}
        inputProps={{ placeholder: "Object name or NORAD number" }}
        onItemSelect={(h) => { close(); select({ kind: "object", norad: h.norad }); }} />
    </>
  );
}
