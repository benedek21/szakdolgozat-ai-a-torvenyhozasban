import os
import re
import sys
import hashlib

import fitz  # PyMuPDF

from main import session

BODY_MIN_SIZE = 10.0 # szövegtörzs
FLAG_SUPERSCRIPT = 1     # a PyMuPDF span „flags” mezőjében a felső index bitje

FONT_BOLD = "TimesNewRomanPS-BoldMT"
FONT_ITALIC = "TimesNewRomanPS-ItalicMT"
FONT_BOLDITAL = "TimesNewRomanPS-BoldItal"

# szakasz fejléc
SECTION_RE = re.compile(r'^(\d+(?:/[A-Z]{1,2})?)\.\s*§')     # a jel két betűs is lehet: 84/ZS. §

# első-rész
PART_RE = re.compile(
    r'^(ELSŐ|MÁSODIK|HARMADIK|NEGYEDIK|ÖTÖDIK|HATODIK|HETEDIK|NYOLCADIK|KILENCEDIK|TIZEDIK|TIZENEGYEDIK|TIZENKETTEDIK|TIZENHARMADIK|TIZENNEGYEDIK|TIZENÖTÖDIK|TIZENHATODIK|TIZENHETEDIK|TIZENNYOLCADIK)\s+RÉSZ$'
)

# "I. fejezet", "XV/A. Fejezet"
CHAPTER_RE = re.compile(r'^([IVXLCDM]+(?:/[A-Z])?)\.\s*Fejezet$')

# mellékletek kezdete
ANNEX_HEAD_RE = re.compile(r'\d+(?:/[A-Z])?\.\s*számú\s+melléklet\s+a[z]?\s.*törvényhez')

# ismétlődő oldal fejléc címsora
RUNNING_HEAD_RE = re.compile(r'^\d{4}\.\s*évi\s+[IVXLCDM]+\.\s*törvény$')
SUBCHAPTER_RE = re.compile(r'^(\d+[a-z]?)\.\s*alfejezet$')

NEW_FORMAT_MARKER = "Lekérdezés ideje:"

def is_centered(spans, page_width, tolerance=25.0):
    """Igaz, ha a sor középre igazított (a címek ilyenek, a törzsszöveg balra zárt)."""
    x0 = min(s["bbox"][0] for s in spans)
    x1 = max(s["bbox"][2] for s in spans)
    return abs(((x0 + x1) / 2) - page_width / 2) < tolerance

def iter_page_lines(page):
    """Az oldal nem üres sorai olvasási sorrendben: ``(y, x, spans)`` hármasok."""
    lines = []
    for block in page.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
            if not spans:
                continue
            y = min(s["bbox"][1] for s in spans)
            x = min(s["bbox"][0] for s in spans)
            lines.append((round(y, 1), round(x, 1), spans))
    lines.sort(key=lambda t: (t[0], t[1]))
    return lines

def classify_line(spans, page_width):
    """Egy sor típusát a tipográfiája alapján állapítja meg.

    Visszatérés: ``(típus, szöveg)``; a lábjegyzetet és az üres sort ``("skip", "")`` jelzi.
    """

    visible = [s for s in spans if not (s.get("flags", 0) & FLAG_SUPERSCRIPT)]
    if not visible:
        return ("skip", "")

    text = "".join(s["text"] for s in visible).strip()
    if not text:
        return ("skip", "")

    head = visible[0]
    font = head.get("font", "")
    max_size = max(s.get("size", 0) for s in visible)

    # 1) apparátus: lábjegyzetek
    if max_size < BODY_MIN_SIZE:
        return ("skip", "")

    # 2) az ismétlődő oldal-fejléc címsora
    if RUNNING_HEAD_RE.match(text):
        return ("skip", "")

    # 3) a dokumentum főcíme
    if font.startswith("Inter"):
        return ("doc_title", text)

    # 4) MELLÉKLET-fejléc
    if ANNEX_HEAD_RE.search(text):
        return ("annex", text)

    # 5) szakasz-fejléc
    if font == FONT_BOLD and SECTION_RE.match(text):
        return ("section", text)
    # 5a) félkövér, középre zárt sor: szakaszcím
    if font == FONT_BOLD and is_centered(visible, page_width):
        return ("section_title", text)

    # 5b) alfejezet-cím: a § jelöléssel
    if SUBCHAPTER_RE.match(text):
        return ("skip", "")

    # 6) szakaszcím (a § feletti cím)
    if font == FONT_BOLDITAL:
        return ("section_title", text)

    # 7) Rész / Fejezet / nagybetűs fejezet-alcím
    if PART_RE.match(text) and is_centered(visible, page_width):
        return ("part", text)
    if CHAPTER_RE.match(text):
        return ("chapter", text)
    if font == FONT_ITALIC and is_centered(visible, page_width) and text.isupper():
        return ("chapter_title", text)

    return ("body", text)

def normalize_text(text):
    """Egységesíti a szóközöket és a § írásmódját (pl. ``14 §`` -> ``14. §``)."""
    if not text:
        return ""
    text = re.sub(r'[\u00a0\u2000-\u200a\u202f\u205f\u3000]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'(\d)\s*\.?\s*§', r'\1. §', text)                # "14 . §", "14§", "14 §" -> "14. §"
    text = re.sub(r'(\(\d+\))([A-ZÁÉÍÓÖŐÚÜŰ])', r'\1 \2', text)     # "(1)Az" -> "(1) Az"
    return text.strip()

HYPHEN_WORD_RE = re.compile(r'\w+-\w+')
HANGING_HYPHEN_RE = re.compile(r'(?:és|vagy|illetve|valamint|illetőleg)\b')

def join_lines(lines, hyphenated=frozenset()):
    """A szakasz sorait egybefüggő szöveggé fűzi, a sorvégi elválasztásokat feloldva.

    ``hyphenated``: a dokumentumban sor közben is kötőjellel írt szavak; ezeknél a kötőjel megmarad.
    """
    out = ""
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if not out:
            out = ln
        elif out.endswith("-") and ln[:1].islower():
            if HANGING_HYPHEN_RE.match(ln):
                out = out + " " + ln            # "adó-" + "és vámhatóság" -> "adó- és vámhatóság"
            elif (re.search(r'\w+-$', out[-80:]) or [""])[0].lower() + re.match(r'\w+', ln)[0].lower() in hyphenated:
                out = out + ln                  # "adó-" + "visszatérítés" -> "adó-visszatérítés"
            else:
                out = out[:-1] + ln             # sorvégi elválasztás: "adó-" + "alany" -> "adóalany"
        else:
            out = out + " " + ln
    return normalize_text(out)

def extract_sections(pdf_path):
    """Egy PDF-ből kinyeri a szakaszokat a hierarchia-metaadatokkal (rész, fejezet, cím).

    Nem megfelelő formátumú PDF-nél ``ValueError``-t dob.
    """
    doc = fitz.open(pdf_path)

    # formátum-ellenőrzés
    probe = "".join(doc[i].get_text() for i in range(min(3, doc.page_count)))
    if NEW_FORMAT_MARKER not in probe:
        doc.close()
        raise ValueError("Nem jó formátumú PDF")

    sections = []
    current = None                                  # az éppen gyűjtött szakasz
    part = chapter = chapter_title = None           # az aktuális hierarchia
    pending_title = None                            # a következő § címe
    prev_kind = None                                # az előző (nem kihagyott) sor típusa
    prev_title_pos = None                           # az előző címsor (oldal, y, betűméret)
    bold_chapter_title = False                      # az előző sor félkövér dőlt fejezetcím volt
    stopped = False

    for pno in range(doc.page_count):
        page = doc[pno]
        pw = page.rect.width

        for y, _x, spans in iter_page_lines(page):
            kind, text = classify_line(spans, pw)

            if kind == "skip" or kind == "doc_title":
                continue

            # a fejezetsor alatt álló félkövér dőlt, csupa nagybetűs sor fejezetcím, nem szakaszcím (ÁFA XIX/B. Fejezet)
            bold_chapter_title = kind == "section_title" and text.isupper() and (prev_kind == "chapter" or bold_chapter_title)
            if bold_chapter_title:
                kind = "chapter_title"

            title_continues = False
            if kind == "section_title":
                size = max(s.get("size", 0) for s in spans)
                if prev_kind == "section_title" and prev_title_pos:
                    ppno, py, psize = prev_title_pos
                    title_continues = text[:1].islower() or (ppno == pno and 0 < y - py <= 1.6 * max(size, psize))
                prev_title_pos = (pno, y, size)
            # a többsoros fejezetcím
            chapter_title_continues = kind == "chapter_title" and prev_kind == "chapter_title"
            prev_kind = kind

            if kind == "annex":
                stopped = True          # a mellékletek nem kerülnek az adatbázisba
                break

            if kind == "part":
                part, chapter, chapter_title, pending_title = text, None, None, None
                continue

            if kind == "chapter":
                chapter, chapter_title, pending_title = text, None, None
                continue

            if kind == "chapter_title":
                chapter_title = join_lines([chapter_title, text]) if chapter_title_continues and chapter_title else text
                continue

            if kind == "section_title":
                # folytatósor: hozzáfűzés, különben új cím
                pending_title = join_lines([pending_title, text]) if title_continues and pending_title else text
                continue

            if kind == "section":
                if current:
                    sections.append(current)        # az előző szakasz lezárása
                m = SECTION_RE.match(text)
                current = {
                    "section_number": f"{m.group(1)}. §",   # kanonikus alak
                    "part": part,
                    "chapter": chapter,
                    "chapter_title": chapter_title,
                    "section_title": pending_title,
                    "page_number": pno + 1,
                    "lines": [],
                }
                # a § jelölés utáni szövegrész ugyanabban a sorban folytatódik
                rest = text[m.end():].strip()
                if rest:
                    current["lines"].append(rest)
                pending_title = None
                continue

            if kind == "body" and current:
                current["lines"].append(text)

        if stopped:
            break

    if current:
        sections.append(current)
    doc.close()

    hyphenated = frozenset(w.lower() for s in sections for ln in s["lines"] for w in HYPHEN_WORD_RE.findall(ln))
    for s in sections:
        s["content"] = join_lines(s.pop("lines"), hyphenated)

    # a 10 karakternél rövidebb találat tördelési maradék, nem szakasz
    return [s for s in sections if len(s["content"]) > 10]

def generate_hash(law_id, section_num, text):
    """A szakasz tartalmának MD5-ujjlenyomata (törvény, szakaszszám és kisbetűs szöveg alapján)."""
    clean_text = f"{law_id}|{section_num}|{text.lower().strip()}"
    return hashlib.md5(clean_text.encode('utf-8')).hexdigest()

def process_pdfs(only_pending=True):
    """Feldolgozza a ``law_versions`` PDF-jeit, és a szakaszokat a ``law_sections`` táblába írja.

    ``only_pending=True``: csak a még fel nem dolgozott (``pending``) verziók; a hibás fájlokat a végén felsorolja.
    """
    with session() as (conn, cursor):
        where = "WHERE processing_status = 'pending'" if only_pending else ""
        cursor.execute(f"SELECT id, source_pdf_path, law_id FROM law_versions {where} ORDER BY id;")
        versions = cursor.fetchall()
        total = len(versions)
        if total == 0:
            print("Nincs feldolgozandó fájl (az összes verzió feldolgozásához: python parser.py --all)")
            return

        ok_files = 0
        failed = []
        for index, (v_id, rel_path, law_id) in enumerate(versions, 1):
            print(f"[{index}/{total}] Feldolgozás: {rel_path}")
            try:
                sections = extract_sections(os.path.join("/app/data", rel_path))
                cursor.executemany("""
                    INSERT INTO law_sections
                        (version_id, section_number, content, content_hash,
                         page_number, part, chapter, chapter_title, section_title)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (version_id, section_number) DO UPDATE
                        SET content       = EXCLUDED.content,
                            content_hash  = EXCLUDED.content_hash,
                            page_number   = EXCLUDED.page_number,
                            part          = EXCLUDED.part,
                            chapter       = EXCLUDED.chapter,
                            chapter_title = EXCLUDED.chapter_title,
                            section_title = EXCLUDED.section_title;
                """, [(v_id, s["section_number"], s["content"], generate_hash(law_id, s["section_number"], s["content"]),
                       s["page_number"], s["part"], s["chapter"], s["chapter_title"], s["section_title"])
                      for s in sections])
                cursor.execute("UPDATE law_versions SET processing_status = 'extracted' WHERE id = %s;", (v_id,))
                conn.commit()
                ok_files += 1
                last = sections[-1]["section_number"] if sections else "-"
                print(f"    {len(sections)} szakasz (utolsó: {last})")
            except Exception as e:
                print(f"    Hiba ({rel_path}): {e}")
                failed.append((rel_path, str(e)))
                conn.rollback()

        print(f"\n{'=' * 60}")
        print(f"Sikeres fájlok: {ok_files}/{total}")
        if failed:
            print(f"Hibás fájlok:   {len(failed)}")
            for path, err in failed:
                print(f"  - {path}: {err}")

if __name__ == "__main__":
    process_pdfs(only_pending="--all" not in sys.argv)
