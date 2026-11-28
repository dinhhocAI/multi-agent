"""Menu data access for order validation, price lookup, and consultant attributes."""

from __future__ import annotations

import csv
import unicodedata
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class MenuItem(BaseModel):
    """One sellable menu item at one size and price."""

    model_config = ConfigDict(frozen=True)

    category: str
    item_name: str
    size: str
    price_vnd: int = Field(ge=0)
    option: str = ""
    huong_vi: str = ""
    thanh_phan_dinh_duong: str = ""


def normalize_text(value: str) -> str:
    """Normalize case and Vietnamese accents for user-facing lookup."""
    decomposed = unicodedata.normalize("NFD", value)
    without_marks = "".join(
        character for character in decomposed if unicodedata.category(character) != "Mn"
    )
    without_marks = without_marks.replace("đ", "d").replace("Đ", "D")
    return " ".join(without_marks.casefold().split())


class MenuRepository:
    """Read-only repository backed by the canonical menu CSV."""

    REQUIRED_COLUMNS = {
        "category",
        "item_name",
        "size",
        "price_vnd",
        "option",
    }

    def __init__(self, csv_path: str | Path) -> None:
        self.csv_path = Path(csv_path)
        self._items = self._load_items()

    def _load_items(self) -> list[MenuItem]:
        with self.csv_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            columns = set(reader.fieldnames or [])
            missing = self.REQUIRED_COLUMNS - columns
            if missing:
                missing_columns = ", ".join(sorted(missing))
                raise ValueError(f"Menu CSV is missing columns: {missing_columns}")

            return [
                MenuItem(
                    category=row["category"].strip(),
                    item_name=row["item_name"].strip(),
                    size=row["size"].strip(),
                    price_vnd=int(row["price_vnd"]),
                    option=row["option"].strip(),
                    huong_vi=row.get("huong_vi", "").strip(),
                    thanh_phan_dinh_duong=row.get("thanh_phan_dinh_duong", "").strip(),
                )
                for row in reader
            ]

    def search(
        self,
        item_name: str,
        size: str = "",
        option: str = "",
    ) -> list[MenuItem]:
        """Find menu rows using accent-insensitive exact names."""
        normalized_name = normalize_text(item_name)
        normalized_size = normalize_text(size)
        normalized_option = normalize_text(option)

        return [
            item
            for item in self._items
            if normalize_text(item.item_name) == normalized_name
            and (not normalized_size or normalize_text(item.size) == normalized_size)
            and (not normalized_option or normalize_text(item.option) == normalized_option)
        ]

    def all_items(self) -> tuple[MenuItem, ...]:
        """Return an immutable snapshot for retrieval and recommendation code."""
        return tuple(self._items)

    def catalog_context(self) -> str:
        """Render canonical menu prices for OrderAgent extraction & validation."""
        grouped: dict[str, tuple[str, list[str]]] = {}
        for item in self._items:
            cat, sizes = grouped.setdefault(item.item_name, (item.category, []))
            sizes.append(f"{item.size}: {item.price_vnd:,} VND")

        lines = ["Verified Highlands Coffee menu (for ordering & pricing):"]
        for item_name, (cat, prices) in grouped.items():
            lines.append(f"- [{cat}] {item_name} -> {', '.join(prices)}")
        return "\n".join(lines)

    def consultant_catalog_context(self) -> str:
        """Render complete 31-item attribute catalog (prices + internal sensory & nutrition notes) for ConsultantAgent."""
        grouped: dict[str, list[MenuItem]] = {}
        for item in self._items:
            grouped.setdefault(item.item_name, []).append(item)

        lines = ["Full 31-item Menu & Internal Attribute Reference (do NOT print numeric scores like 3/5 directly to users):"]
        for item_name, rows in grouped.items():
            cat = rows[0].category
            prices = ", ".join(f"{r.size} {r.price_vnd:,}đ" for r in rows)
            opt = f" | Tùy chọn: {rows[0].option}" if rows[0].option else ""
            flavor = f" | Vị(nội bộ): {rows[0].huong_vi}" if rows[0].huong_vi else ""
            nutrition = f" | Thành phần: {rows[0].thanh_phan_dinh_duong}" if rows[0].thanh_phan_dinh_duong else ""
            lines.append(f"- [{cat}] {item_name}: {prices}{opt}{flavor}{nutrition}")
        return "\n".join(lines)
