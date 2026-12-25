"""Unified data-source resolution separating KuaiRec real accounts from simulated platform accounts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from creator_ops.platform import PlatformRepository

from .kuairec_repo import KuaiRecRepository


@dataclass(frozen=True, slots=True)
class ResolvedCreatorContext:
    """Trusted server-side identity + data source metadata for a creator session."""

    creator_id: str
    display_name: str
    data_source: str  # 'kuairec_real' | 'platform_simulated'
    data_version: str
    reference_date: str
    is_historical_dataset: bool
    author_id: int | None
    client_platform: str
    client_version: str
    user_role: str
    primary_category: str
    video_count: int
    date_min: str | None
    date_max: str | None
    sample_scope_note: str


class DataSourceRouter:
    """
    Resolves creator identity across both `platform_simulated` (`cr_*`) and
    `kuairec_real` (`kr_author_*`) without ever blending or mislabeling sources.
    """

    def __init__(
        self,
        platform_repo: PlatformRepository,
        kuairec_repo: KuaiRecRepository | None = None,
    ) -> None:
        self.platform_repo = platform_repo
        self.kuairec_repo = kuairec_repo

    @property
    def kuairec_ready(self) -> bool:
        return self.kuairec_repo is not None and self.kuairec_repo.is_ready()

    def resolve_creator(
        self,
        creator_id: str,
        *,
        as_of_date: str | None = None,
    ) -> ResolvedCreatorContext:
        cid = creator_id.strip()
        if cid.startswith("kr_author_") and self.kuairec_ready and self.kuairec_repo is not None:
            prof = self.kuairec_repo.get_author_profile(cid)
            if prof is None:
                raise KeyError(f"KuaiRec author '{cid}' not found.")
            eff_date = as_of_date or str(prof["reference_date"])
            return ResolvedCreatorContext(
                creator_id=str(prof["creator_key"]),
                display_name=str(prof["display_name"]),
                data_source="kuairec_real",
                data_version=str(prof["data_version"]),
                reference_date=eff_date,
                is_historical_dataset=True,
                author_id=int(prof["author_id"]),
                client_platform="web",
                client_version="4.12.0",
                user_role="creator",
                primary_category=str(prof["primary_category"]),
                video_count=int(prof["video_count"]),
                date_min=prof.get("first_date"),
                date_max=prof.get("last_date"),
                sample_scope_note=str(prof["sample_scope_note"]),
            )

        from creator_ops.domain import derive_user_role

        profile = self.platform_repo.get_creator_profile(cid)
        if profile is None:
            raise KeyError(f"Creator '{cid}' not found.")
        seed_meta = self.platform_repo.get_seed_meta()
        eff_date = as_of_date or self.platform_repo.get_anchor_date()
        roll = profile.get("rolling_30d") or {}
        return ResolvedCreatorContext(
            creator_id=cid,
            display_name=str(profile["display_name"]),
            data_source="platform_simulated",
            data_version=str(seed_meta.get("seed_version") or "platform_sim_v1"),
            reference_date=eff_date,
            is_historical_dataset=False,
            author_id=None,
            client_platform=str(profile["client_platform"]),
            client_version=str(profile["client_version"]),
            user_role=derive_user_role(profile),
            primary_category=str(profile["primary_category"]),
            video_count=int(profile.get("video_count") or 0),
            date_min=roll.get("window_start"),
            date_max=eff_date,
            sample_scope_note=(
                "该账号属于 CreatorOps 模拟平台业务数据（含模拟账号权限、资格规则、24h流量来源与精细留存曲线），"
                "非快手 KuaiRec 真实原始数据。"
            ),
        )

    def list_unified_creators(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """List KuaiRec real demo authors followed by simulated platform creators with clear tags."""
        out: list[dict[str, Any]] = []
        if self.kuairec_ready and self.kuairec_repo is not None:
            for a in self.kuairec_repo.list_demo_authors(limit=20):
                out.append(
                    {
                        "creator_id": a["creator_key"],
                        "handle": f"@kr_{a['author_id']}",
                        "display_name": a["display_name"],
                        "primary_category": a["primary_category"],
                        "tier": "kuairec_real",
                        "follower_count": int(a["total_follows"]),
                        "is_real_name_verified": True,
                        "is_incentive_enabled": False,
                        "client_platform": "web",
                        "client_version": "4.12.0",
                        "account_status": "active",
                        "video_count": int(a["video_count"]),
                        "data_source": "kuairec_real",
                        "date_range": {"start": a["first_date"], "end": a["last_date"]},
                        "sample_note": a["demo_note"],
                        "total_plays": int(a["total_plays"]),
                    }
                )
        for c in self.platform_repo.list_creators(limit=limit):
            out.append(
                {
                    **c,
                    "data_source": "platform_simulated",
                    "date_range": None,
                    "sample_note": "模拟平台业务账号（支持资格规则、24h漏斗与精细留存演示）",
                }
            )
        return out
