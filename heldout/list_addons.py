"""Parse the Wesnoth 1.18 add-on server listing into structured rows."""
import html, json, re, sys
from datetime import datetime, timezone

def parse(page: str):
    body = page[page.find("<tbody"):]
    rows = []
    for tr in re.findall(r"<tr>(.*?)</tr>", body, re.S):
        tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)
        if len(tds) < 6:
            continue
        typ = re.sub(r"<div.*", "", tds[0], flags=re.S).strip()
        name = re.search(r"<span hidden>(.*?)</span>", tds[2])
        title = re.search(r"<b>(.*?)</b>", tds[2])
        version = re.search(r"Version:</span>\s*([^<]+)", tds[2])
        author = re.search(r"Author:</span>\s*([^<]+)", tds[2])
        url = re.search(r'href="(https://files\.wesnoth\.org/addons/[^"]+)"', tds[2])
        forum = re.search(r'href="(https://r\.wesnoth\.org/t(\d+))"', tr)
        down = re.search(r"<b>(\d+)</b> down<br/>(\d+) up", tds[4])
        ts = re.search(r"<span hidden>(\d+)</span>", tds[5])
        desc = re.search(r"<pre>(.*?)</pre>", tds[1], re.S)
        size = re.search(r"<span hidden>(\d+)</span>", tds[3])
        rows.append({
            "type": typ, "name": name.group(1) if name else None,
            "title": html.unescape(title.group(1)) if title else None,
            "version": version.group(1).strip() if version else None,
            "author": html.unescape(author.group(1).strip()) if author else None,
            "url": url.group(1) if url else None,
            "forum_topic": int(forum.group(2)) if forum else None,
            "downloads": int(down.group(1)) if down else None, "uploads": int(down.group(2)) if down else None,
            "updated": datetime.fromtimestamp(int(ts.group(1)), timezone.utc).date().isoformat() if ts else None,
            "size": int(size.group(1)) if size else None,
            "description": html.unescape(desc.group(1)).strip()[:400] if desc else "",
        })
    return rows

if __name__ == "__main__":
    rows = parse(open(sys.argv[1], errors="replace").read())
    json.dump(rows, open(sys.argv[2], "w"), indent=1)
    camps = [r for r in rows if r["type"].startswith("Campaign")]
    print(len(rows), "add-ons,", len(camps), "campaigns")
