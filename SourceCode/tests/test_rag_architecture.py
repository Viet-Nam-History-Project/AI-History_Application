import json
import unittest
from types import SimpleNamespace

from src.api.models import ChatRequest
from src.api.rag.contracts import EvidenceItem, GeneratedAnswer, UnifiedPlan
from src.api.rag.evidence import EvidenceTools, ModelEvidenceSelector
from src.api.rag.generator import (
    memory_anchor_instruction,
    remove_redundant_opening_heading,
)
from src.api.rag.pipeline import GroundedRagPipeline
from src.api.rag.verifier import should_verify


class _ChatCompletions:
    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        payload = self.payloads.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))
        )])


class _Embeddings:
    def create(self, *, input, **_kwargs):
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2]) for _ in input])


class _Client:
    def __init__(self, payloads):
        self.chat = SimpleNamespace(completions=_ChatCompletions(payloads))
        self.embeddings = _Embeddings()


class _FailingChatCompletions:
    @staticmethod
    def create(**_kwargs):
        raise RuntimeError("selector unavailable")


class _FailingClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=_FailingChatCompletions())


class _Published:
    @staticmethod
    def search(_query, _limit):
        return []


class _Repository:
    published = _Published()

    @staticmethod
    def retrieve_hybrid(_query, _embedding, _limit, **_kwargs):
        return {
            "items": [{
                "id": "e1",
                "text": "Liên quân Pháp - Tây Ban Nha nổ súng vào Đà Nẵng ngày 1/9/1858.",
                "heading": "Mở đầu cuộc xâm lược",
                "sourceId": "book-1",
                "sourceTitle": "Lịch sử Việt Nam",
                "pageStart": 20,
                "score": 0.98,
                "channels": ["fulltext"],
                "relatedEntities": ["Đà Nẵng"],
            }],
            "candidateCount": 1,
            "queryTerms": ["xâm lược", "Đà Nẵng"],
            "exactMatchCount": 1,
            "channels": ["fulltext"],
        }


class _QueryDiversityRepository:
    published = _Published()

    @staticmethod
    def retrieve_hybrid(query, _embedding, limit, **_kwargs):
        configured = {
            "câu hỏi chung": ("broad", 0.99),
            "tìm các nhóm": ("groups", 0.75),
            "tìm vai trò đóng góp": ("roles", 0.25),
        }
        prefix, base_score = configured.get(
            query,
            (("groups", 0.75) if "nhóm" in query else ("roles", 0.25)),
        )
        return {
            "items": [
                {
                    "id": f"{prefix}-{index}",
                    "text": f"{prefix} evidence {index}",
                    "score": base_score - index * 0.001,
                }
                for index in range(limit)
            ],
            "candidateCount": limit,
            "queryTerms": [prefix],
            "exactMatchCount": 0,
            "channels": ["vector"],
        }

    @staticmethod
    def retrieve_subject_evidence(_subjects, *, limit=240):
        return [
            {
                "id": "subject-broad",
                "text": "Sự kiện có sự tham gia rộng rãi của toàn dân.",
                "score": 0.9,
                "channels": ["subject_scan"],
            },
            {
                "id": "subject-groups",
                "text": (
                    "Trong sự kiện, công nhân giữ vai trò tiên phong; "
                    "nông dân là lực lượng cơ bản và trí thức tham gia tổ chức."
                ),
                "score": 0.5,
                "channels": ["subject_scan"],
            },
        ][:limit]


class _TemporalRepository:
    published = _Published()

    @staticmethod
    def retrieve_hybrid(_query, _embedding, _limit, **_kwargs):
        return {
            "items": [
                {
                    "id": "correct-period",
                    "text": "Hỏa lực trong Chiến tranh cục bộ.",
                    "yearStart": 1965,
                    "yearEnd": 1968,
                    "score": 0.8,
                },
                {
                    "id": "wrong-period",
                    "text": "Tên lửa TOW trong mùa hè 1972.",
                    "yearStart": 1972,
                    "yearEnd": 1972,
                    "score": 0.99,
                },
                {
                    "id": "undated",
                    "text": "Đoạn không có metadata năm.",
                    "score": 0.7,
                },
            ],
            "candidateCount": 3,
            "queryTerms": ["chiến tranh cục bộ"],
            "exactMatchCount": 0,
            "channels": ["vector"],
        }


PROMPTS = {
    "system": "Trợ lý lịch sử",
    "query_normalization": "Sửa lỗi rõ nghĩa",
    "answer_planning": "Lập kế hoạch linh hoạt",
    "presentation": "Trả lời tự nhiên",
    "output_contract": "Không ghi [1]",
}


class UnifiedRagArchitectureTest(unittest.TestCase):
    @staticmethod
    def _period(slug, title, start=None, end=None):
        return EvidenceItem(
            slug, title, heading=title, score=0.99,
            year_start=start, year_end=end,
            published_content_path="periods.json",
            published_content_id=slug,
            published_content_type="period",
        )

    def test_period_suggestions_use_requested_years_and_exclude_boundary_periods(self):
        plan = UnifiedPlan.from_dict({
            "standaloneQuestion": "Tóm tắt thời kỳ kháng chiến",
            "suggestionType": "period",
            "yearStart": 1858,
            "yearEnd": 1975,
        }, "question")
        against_france = self._period(
            "chong-thuc-dan-phap", "Kháng chiến chống thực dân Pháp", 1858, 1954,
        )
        target = self._period(
            "khang-chien-chong-my", "Cuộc kháng chiến chống Mỹ", 1954, 1975,
        )
        ancient = self._period(
            "buoi-dau-dung-nuoc-va-giu-nuoc", "Buổi đầu dựng nước và giữ nước",
        )
        for question in (
            "Tóm tắt giai đoạn 1954-1975",
            "Tóm tắt giai đoạn 1954–1975",
            "Tóm tắt từ năm 1954 đến năm 1975",
        ):
            with self.subTest(question=question):
                suggestions = GroundedRagPipeline._content_suggestions(
                    plan, [against_france, ancient, target], (against_france.id,),
                    "Kháng chiến chống thực dân Pháp kết thúc vào năm 1954.",
                    question=question,
                )
                self.assertEqual(
                    [item.app_path for item in suggestions],
                    ["/period-detail/khang-chien-chong-my"],
                )

    def test_period_suggestions_do_not_fill_slots_with_other_eras(self):
        plan = UnifiedPlan.from_dict({
            "standaloneQuestion": "Tóm tắt thời kỳ chống Mỹ",
            "suggestionType": "period",
        }, "question")
        target = self._period("khang-chien-chong-my", "Cuộc kháng chiến chống Mỹ")
        other = self._period("bao-ve-nen-doc-lap", "Bảo vệ nền độc lập")
        answer = "Bảo vệ nền độc lập là bối cảnh chung."

        suggestions = GroundedRagPipeline._content_suggestions(
            plan, [other, target], (other.id,), answer,
        )
        self.assertEqual([item.title for item in suggestions], [target.heading])
        self.assertEqual(
            GroundedRagPipeline._content_suggestions(plan, [other], (other.id,), answer),
            [],
        )

    def test_period_suggestions_allow_multiple_eras_in_requested_scope(self):
        plan = UnifiedPlan.from_dict({
            "standaloneQuestion": "Tóm tắt lịch sử Việt Nam trong khoảng này",
            "suggestionType": "period",
            "yearStart": 1945,
            "yearEnd": 1975,
        }, "question")
        first = self._period("first", "Thời kỳ thứ nhất", 1930, 1954)
        second = self._period("second", "Thời kỳ thứ hai", 1954, 1975)
        later = self._period("later", "Thời kỳ thứ ba", 1975, 1990)

        suggestions = GroundedRagPipeline._content_suggestions(
            plan, [later, first, second], (later.id,), "Tóm tắt theo từng thời kỳ.",
        )
        self.assertEqual([item.title for item in suggestions], [second.heading, first.heading])

    def test_content_suggestion_uses_verified_firebase_path(self):
        plan = UnifiedPlan.from_dict({
            "standaloneQuestion": "Sự kiện A diễn ra khi nào?",
            "suggestionType": "event",
        }, "question")
        item = EvidenceItem(
            "published:event-a",
            "Sự kiện A diễn ra năm 1901.",
            heading="Sự kiện A",
            score=0.92,
            channels=["published_content"],
            curated=True,
            published_content_path="periods/p/stages/s/events.json",
            published_content_id="event-a",
            published_content_type="event",
        )

        suggestions = GroundedRagPipeline._content_suggestions(
            plan, [item], (item.id,), "Sự kiện A diễn ra năm 1901."
        )

        self.assertEqual(len(suggestions), 1)
        self.assertEqual(
            suggestions[0].firestore_path,
            "/periods/p/stages/s/events/event-a",
        )
        self.assertEqual(suggestions[0].app_path, "/event/p/s/event-a")

    def test_content_suggestion_rejects_unsafe_or_non_event_paths(self):
        plan = UnifiedPlan.from_dict({
            "standaloneQuestion": "Sự kiện nào?",
            "suggestionType": "event",
        }, "question")
        unsafe = EvidenceItem(
            "unsafe",
            "Nội dung",
            heading="Không an toàn",
            published_content_path="periods/../stages/s/events.json",
            published_content_id="event-a",
            published_content_type="event",
        )
        person = EvidenceItem(
            "person",
            "Nội dung",
            heading="Nhân vật",
            published_content_path="persons/p/person-a/events.json",
            published_content_id="event-a",
            published_content_type="event",
        )

        self.assertEqual(
            GroundedRagPipeline._content_suggestions(
                plan,
                [unsafe, person],
                (unsafe.id, person.id),
                "Nội dung",
            ),
            [],
        )

    def test_event_suggestions_exclude_lexically_similar_other_campaigns(self):
        plan = UnifiedPlan.from_dict({
            "standaloneQuestion": "Chiến dịch Điện Biên Phủ diễn ra như thế nào?",
            "subject": "Chiến dịch Điện Biên Phủ",
            "suggestionType": "event",
        }, "question")

        def event(item_id: str, title: str, score: float) -> EvidenceItem:
            return EvidenceItem(
                item_id,
                title,
                heading=title,
                score=score,
                published_content_path="periods/p/stages/s/events.json",
                published_content_id=item_id,
                published_content_type="event",
            )

        target = event(
            "chien-thang-dien-bien-phu-1954",
            "Chiến thắng Điện Biên Phủ (1954)",
            0.86,
        )
        geneva = event("hiep-dinh-geneve-1954", "Hiệp định Genève 1954", 0.72)
        on_air = event(
            "dien-bien-phu-tren-khong-1972",
            "Chiến dịch Điện Biên Phủ Trên Không 1972",
            0.98,
        )
        border = event("chien-dich-bien-gioi-1950", "Chiến dịch Biên Giới 1950", 0.95)

        suggestions = GroundedRagPipeline._content_suggestions(
            plan,
            [geneva, on_air, border, target],
            (geneva.id, on_air.id, border.id, target.id),
            (
                "Chiến dịch kết thúc với chiến thắng quyết định. "
                "Thắng lợi tạo điều kiện cho Hiệp định Genève 1954."
            ),
        )

        self.assertEqual(
            [item.title for item in suggestions],
            ["Chiến thắng Điện Biên Phủ (1954)", "Hiệp định Genève 1954"],
        )

    def test_person_question_only_suggests_person_profiles(self):
        plan = UnifiedPlan.from_dict({
            "standaloneQuestion": "Ai là nhân vật tiêu biểu thời chống Mỹ?",
            "suggestionType": "person",
        }, "question")
        event = EvidenceItem(
            "event",
            "Một sự kiện liên quan.",
            heading="Một sự kiện",
            score=0.99,
            published_content_path="periods/p/stages/s/events.json",
            published_content_id="event-a",
            published_content_type="event",
        )
        person = EvidenceItem(
            "person",
            "Nguyễn Văn Trỗi là một nhân vật tiêu biểu.",
            heading="Nguyễn Văn Trỗi",
            score=0.75,
            published_content_path="persons/khang-chien-chong-my/nguyen-van-troi.json",
            published_content_id="nguyen-van-troi",
            published_content_type="person",
        )
        unmentioned_person = EvidenceItem(
            "other-person",
            "Một nhân vật khác cũng thuộc thời kỳ.",
            heading="Nhân vật khác",
            score=0.98,
            published_content_path="persons/khang-chien-chong-my/nhan-vat-khac.json",
            published_content_id="nhan-vat-khac",
            published_content_type="person",
        )

        suggestions = GroundedRagPipeline._content_suggestions(
            plan,
            [event, person, unmentioned_person],
            (event.id,),
            "Nhân vật tiêu biểu gồm Nguyễn Văn Trỗi.",
        )

        self.assertEqual(len(suggestions), 1)
        self.assertEqual(suggestions[0].content_type, "person")
        self.assertEqual(
            suggestions[0].firestore_path,
            "/periods_person/khang-chien-chong-my/persons/nguyen-van-troi",
        )
        self.assertEqual(
            suggestions[0].app_path,
            "/person/khang-chien-chong-my/nguyen-van-troi",
        )

    def test_none_suggestion_type_does_not_show_unrelated_content(self):
        plan = UnifiedPlan.from_dict({
            "standaloneQuestion": "Hãy giải thích rõ hơn.",
            "suggestionType": "none",
        }, "question")
        event = EvidenceItem(
            "event",
            "Một sự kiện liên quan gián tiếp.",
            heading="Một sự kiện",
            published_content_path="periods/p/stages/s/events.json",
            published_content_id="event-a",
            published_content_type="event",
        )

        self.assertEqual(
            GroundedRagPipeline._content_suggestions(
                plan, [event], (event.id,), "Câu trả lời."
            ),
            [],
        )

    def test_person_suggestions_follow_answer_order_beyond_three_items(self):
        plan = UnifiedPlan.from_dict({
            "standaloneQuestion": "Ai là nhân vật tiêu biểu?",
            "suggestionType": "person",
        }, "question")
        names = ["Nhân vật Một", "Nhân vật Hai", "Nhân vật Ba", "Nhân vật Bốn"]
        items = [
            EvidenceItem(
                f"person-{index}",
                f"Hồ sơ {name}",
                heading=name,
                score=1.0 - index * 0.1,
                published_content_path=f"persons/p/person-{index}.json",
                published_content_id=f"person-{index}",
                published_content_type="person",
            )
            for index, name in enumerate(reversed(names), start=1)
        ]

        suggestions = GroundedRagPipeline._content_suggestions(
            plan,
            items,
            (),
            "Tiêu biểu gồm " + ", ".join(names) + ".",
        )

        self.assertEqual([item.title for item in suggestions], names)
        self.assertEqual(len(suggestions), 4)

    def test_temporal_gate_removes_only_provably_disjoint_evidence(self):
        tools = EvidenceTools(_Client([]), "embedding", _TemporalRepository())
        plan = UnifiedPlan.from_dict({
            "standaloneQuestion": "Hỏa lực Mỹ trong Chiến tranh cục bộ?",
            "yearStart": 1965,
            "yearEnd": 1968,
            "requirements": [{
                "id": "firepower", "question": "Hỏa lực thay đổi thế nào?",
                "answerType": "timeline", "required": True,
            }],
        }, "question")

        items, diagnostics = tools.retrieve(plan)

        self.assertEqual(
            {item.id for item in items},
            {"correct-period", "undated"},
        )
        self.assertEqual(diagnostics["temporal_filtered_count"], 1)

    def test_multi_window_requirement_needs_dated_evidence_from_each_side(self):
        client = _Client([{
            "requirementEvidence": [{
                "requirementId": "change", "evidenceIds": ["before"],
            }],
            "missingRequirements": [],
            "conflicts": [],
        }])
        selector = ModelEvidenceSelector(client, "model")
        plan = UnifiedPlan.from_dict({
            "standaloneQuestion": "Điểm thay đổi trước và sau năm 1968?",
            "timeWindows": [
                {"id": "before", "start": 1965, "end": 1968, "label": "Trước"},
                {"id": "after", "start": 1969, "end": 1972, "label": "Sau"},
            ],
            "requirements": [{
                "id": "change", "question": "Điểm thay đổi?",
                "answerType": "comparison", "required": True,
                "timeWindowIds": ["before", "after"],
            }],
        }, "question")
        selected = selector.select(plan, [
            EvidenceItem("before", "Giai đoạn trước", year_start=1965, year_end=1968),
        ])

        self.assertIn("change", selected.missing_requirements)

    def test_memory_anchor_guidance_adapts_to_answer_mode(self):
        direct = UnifiedPlan.from_dict({
            "standaloneQuestion": "Ai lãnh đạo?",
            "mode": "direct_fact",
            "requirements": [
                {"id": "leader", "question": "Ai lãnh đạo?", "required": True},
            ],
        }, "Ai lãnh đạo?")
        explanation = UnifiedPlan.from_dict({
            "standaloneQuestion": "Vì sao sự kiện thành công?",
            "mode": "explanatory_rag",
            "requirements": [
                {"id": "cause", "question": "Vì sao?", "required": True},
            ],
        }, "Vì sao sự kiện thành công?")
        comparison = UnifiedPlan.from_dict({
            "standaloneQuestion": "So sánh hai sự kiện",
            "mode": "comparison",
            "requirements": [
                {"id": "compare", "question": "Giống và khác?", "required": True},
            ],
        }, "So sánh hai sự kiện")
        participants = UnifiedPlan.from_dict({
            "standaloneQuestion": "Những lực lượng nào tham gia?",
            "mode": "explanatory_rag",
            "requirements": [
                {
                    "id": "groups", "question": "Có những nhóm nào?",
                    "answerType": "participant_groups", "required": True,
                },
                {
                    "id": "roles", "question": "Mỗi nhóm có vai trò gì?",
                    "answerType": "participant_roles", "required": True,
                },
            ],
        }, "Những lực lượng nào tham gia?")

        self.assertIn("không thêm mục từ khóa", memory_anchor_instruction(direct))
        self.assertIn("Từ khóa ghi nhớ", memory_anchor_instruction(explanation))
        self.assertIn("lãnh đạo đúng đắn, kịp thời", memory_anchor_instruction(explanation))
        self.assertIn("Từ khóa đối chiếu", memory_anchor_instruction(comparison))
        self.assertIn("vai trò hoặc hình thức tham gia", memory_anchor_instruction(participants))
        self.assertIn("Phân biệt cơ quan lãnh đạo", memory_anchor_instruction(participants))

    def test_redundant_question_heading_is_removed_but_content_heading_is_kept(self):
        question = "Vì sao Cách mạng tháng Tám năm 1945 thắng lợi nhanh chóng?"
        repeated = (
            "## Vì sao Cách mạng tháng Tám 1945 thắng lợi nhanh chóng?\n\n"
            "Có hai nhóm nguyên nhân chính."
        )
        shortened = (
            "## Vì sao thắng lợi diễn ra nhanh chóng?\n\n"
            "Có hai nhóm nguyên nhân chính."
        )
        useful = "## Nền tảng chuẩn bị lâu dài\n\nCó sự chuẩn bị về lực lượng."

        self.assertEqual(
            remove_redundant_opening_heading(repeated, question),
            "Có hai nhóm nguyên nhân chính.",
        )
        self.assertEqual(
            remove_redundant_opening_heading(shortened, question),
            "Có hai nhóm nguyên nhân chính.",
        )
        self.assertEqual(remove_redundant_opening_heading(useful, question), useful)

    def test_plan_keeps_only_general_modes_and_atomic_requirements(self):
        plan = UnifiedPlan.from_dict({
            "standaloneQuestion": "Điện Biên Phủ diễn ra thế nào và ai chỉ huy?",
            "mode": "graph_multihop",
            "subject": "Chiến dịch Điện Biên Phủ",
            "requirements": [
                {"id": "progress", "question": "Diễn biến thế nào?", "answerType": "progress", "required": True},
                {"id": "leader", "question": "Ai chỉ huy?", "answerType": "person_role", "required": True},
            ],
            "retrievalQueries": ["diễn biến Điện Biên Phủ", "chỉ huy Điện Biên Phủ"],
            "outputStyle": "sections",
        }, "original")
        self.assertEqual(plan.mode, "graph_multihop")
        self.assertEqual([item.id for item in plan.requirements], ["progress", "leader"])

    def test_evidence_tools_merge_duplicate_candidates(self):
        tools = EvidenceTools(_Client([]), "embedding", _Repository())
        plan = UnifiedPlan.from_dict({
            "standaloneQuestion": "Pháp bắt đầu xâm lược ở đâu?",
            "requirements": [{"id": "r1", "question": "ở đâu", "answerType": "location", "required": True}],
            "retrievalQueries": ["Pháp mở đầu xâm lược Việt Nam"],
        }, "question")
        items, diagnostics = tools.retrieve(plan)
        self.assertEqual([item.id for item in items], ["e1"])
        self.assertGreaterEqual(diagnostics["candidate_count"], 1)

    def test_evidence_tools_reserve_candidates_for_each_semantic_query(self):
        tools = EvidenceTools(_Client([]), "embedding", _QueryDiversityRepository())
        plan = UnifiedPlan.from_dict({
            "standaloneQuestion": "câu hỏi chung",
            "requirements": [
                {
                    "id": "groups", "question": "Các nhóm?",
                    "answerType": "participant_groups", "required": True,
                },
                {
                    "id": "roles", "question": "Vai trò?",
                    "answerType": "participant_roles", "required": True,
                },
            ],
            "retrievalQueries": ["tìm các nhóm", "tìm vai trò đóng góp"],
        }, "câu hỏi chung")

        items, _ = tools.retrieve(plan, candidate_k=18)

        self.assertLessEqual(len(items), 48)
        self.assertTrue(any(item.id.startswith("groups-") for item in items))
        self.assertTrue(any(item.id.startswith("roles-") for item in items))

    def test_participant_inventory_reserves_detailed_same_subject_evidence(self):
        tools = EvidenceTools(_Client([]), "embedding", _QueryDiversityRepository())
        plan = UnifiedPlan.from_dict({
            "standaloneQuestion": "câu hỏi chung",
            "subject": "Sự kiện",
            "requirements": [
                {
                    "id": "groups", "question": "Các nhóm?",
                    "answerType": "participant_groups", "required": True,
                },
                {
                    "id": "roles", "question": "Vai trò?",
                    "answerType": "participant_roles", "required": True,
                },
            ],
            "retrievalQueries": [
                "tìm các nhóm công nhân nông dân trí thức",
                "tìm vai trò đóng góp",
            ],
        }, "câu hỏi chung")

        items, diagnostics = tools.retrieve(plan, candidate_k=18)

        self.assertIn("subject-groups", [item.id for item in items])
        self.assertIn("subject_detail_scan", diagnostics["channels"])

    def test_selector_only_accepts_candidate_ids(self):
        client = _Client([{
            "requirementEvidence": [{"requirementId": "r1", "evidenceIds": ["made-up", "e1"]}],
            "missingRequirements": [],
            "conflicts": [],
        }])
        selector = ModelEvidenceSelector(client, "model")
        plan = UnifiedPlan.from_dict({
            "standaloneQuestion": "câu hỏi",
            "requirements": [{"id": "r1", "question": "câu hỏi", "answerType": "fact", "required": True}],
            "retrievalQueries": ["câu hỏi"],
        }, "câu hỏi")
        selected = selector.select(plan, [EvidenceItem("e1", "bằng chứng")])
        self.assertEqual(selected.evidence_ids, ("e1",))

    def test_selector_receives_participant_completeness_contract(self):
        client = _Client([{
            "requirementEvidence": [
                {"requirementId": "groups", "evidenceIds": ["e1"]},
            ],
            "missingRequirements": ["roles"],
            "conflicts": [],
        }])
        selector = ModelEvidenceSelector(client, "model")
        plan = UnifiedPlan.from_dict({
            "standaloneQuestion": "Những lực lượng nào tham gia?",
            "requirements": [
                {
                    "id": "groups", "question": "Những nhóm nào?",
                    "answerType": "participant_groups", "required": True,
                },
                {
                    "id": "roles", "question": "Vai trò từng nhóm?",
                    "answerType": "participant_roles", "required": True,
                },
            ],
        }, "Những lực lượng nào tham gia?")

        selector.select(plan, [EvidenceItem("e1", "Toàn dân tham gia")])
        prompt = client.chat.completions.calls[0]["messages"][1]["content"]

        self.assertIn("toàn dân", prompt)
        self.assertIn("hình thức tham gia hoặc đóng góp", prompt)

    def test_selector_failure_fails_closed_instead_of_reusing_top_chunks(self):
        selector = ModelEvidenceSelector(_FailingClient(), "model")
        plan = UnifiedPlan.from_dict({
            "standaloneQuestion": "Ai chỉ huy và diễn ra khi nào?",
            "requirements": [
                {"id": "leader", "question": "Ai chỉ huy?", "answerType": "person_role", "required": True},
                {"id": "time", "question": "Khi nào?", "answerType": "date", "required": True},
            ],
            "retrievalQueries": ["chỉ huy và thời gian"],
        }, "Ai chỉ huy và diễn ra khi nào?")
        selected = selector.select(plan, [EvidenceItem("e1", "một đoạn có điểm cao")])
        self.assertEqual(selected.evidence_ids, ())
        self.assertEqual(set(selected.missing_requirements), {"leader", "time"})
        self.assertTrue(selected.conflicts)

    def test_high_risk_question_runs_single_verifier(self):
        plan = UnifiedPlan.from_dict({
            "standaloneQuestion": "Khi nào?",
            "requirements": [{"id": "r1", "question": "Khi nào?", "answerType": "date", "required": True}],
            "retrievalQueries": ["khi nào"],
            "requiresVerification": True,
        }, "Khi nào?")
        generated = SimpleNamespace(answer="Năm 1945", claims=())
        self.assertTrue(should_verify(plan, generated, ()))

    def test_generated_claims_expose_requirement_coverage(self):
        generated = GeneratedAnswer(
            answer="Một điều kiện trực tiếp và một nền tảng lâu dài.",
            claims=(
                {
                    "text": "Điều kiện trực tiếp.",
                    "evidenceIds": ["e1"],
                    "requirementIds": ["trigger"],
                    "risk": "low",
                },
                {
                    "text": "Nền tảng lâu dài.",
                    "evidenceIds": ["e2"],
                    "requirementIds": ["foundation", "foundation"],
                    "risk": "low",
                },
            ),
        )
        self.assertEqual(
            generated.covered_requirement_ids,
            ("trigger", "foundation"),
        )

    def test_selector_computes_missing_required_requirement(self):
        client = _Client([{
            "requirementEvidence": [
                {"requirementId": "foundation", "evidenceIds": ["e1"]},
            ],
            "missingRequirements": [],
            "conflicts": [],
        }])
        selector = ModelEvidenceSelector(client, "model")
        plan = UnifiedPlan.from_dict({
            "standaloneQuestion": "Vì sao sự kiện thành công nhanh chóng?",
            "requirements": [
                {
                    "id": "trigger",
                    "question": "Điều kiện trực tiếp nào mở ra thời cơ?",
                    "answerType": "immediate_causal_condition",
                    "required": True,
                },
                {
                    "id": "foundation",
                    "question": "Nền tảng nào giúp tận dụng thời cơ?",
                    "answerType": "enabling_causes",
                    "required": True,
                },
            ],
            "retrievalQueries": ["nguyên nhân trực tiếp và nền tảng"],
        }, "Vì sao sự kiện thành công nhanh chóng?")
        selected = selector.select(plan, [EvidenceItem("e1", "Nền tảng lâu dài")])
        self.assertEqual(selected.missing_requirements, ("trigger",))

    def test_pipeline_preserves_api_and_uses_corrected_verified_answer(self):
        client = _Client([
            {
                "standaloneQuestion": "Thực dân Pháp bắt đầu xâm lược Việt Nam ở đâu, khi nào?",
                "mode": "direct_fact", "subject": "cuộc xâm lược Việt Nam của Pháp",
                "requirements": [
                    {"id": "place", "question": "Bắt đầu ở đâu?", "answerType": "location", "required": True},
                    {"id": "time", "question": "Bắt đầu khi nào?", "answerType": "date", "required": True},
                ],
                "retrievalQueries": ["Pháp Tây Ban Nha nổ súng mở đầu xâm lược Việt Nam"],
                "scope": "Việt Nam", "dateRange": "1858", "outputStyle": "direct",
                "requiresVerification": True, "ambiguity": "",
            },
            {
                "requirementEvidence": [
                    {"requirementId": "place", "evidenceIds": ["e1"]},
                    {"requirementId": "time", "evidenceIds": ["e1"]},
                ],
                "missingRequirements": [], "conflicts": [],
            },
            {
                "answer": "Pháp bắt đầu xâm lược Việt Nam tại Đà Nẵng ngày 1/9/1858.",
                "claims": [{
                    "text": "Pháp nổ súng tại Đà Nẵng ngày 1/9/1858.",
                    "evidenceIds": ["e1"],
                    "requirementIds": ["place", "time"],
                    "risk": "high",
                }],
            },
            {
                "status": "supported",
                "correctedAnswer": "",
                "unsupportedClaims": [], "missingRequirementIds": [],
                "requirementCoverage": [
                    {"requirementId": "place", "status": "covered", "note": ""},
                    {"requirementId": "time", "status": "covered", "note": ""},
                ],
                "notes": [],
            },
        ])
        logs = []
        pipeline = GroundedRagPipeline(
            client=client, model="model", embedding_model="embedding",
            repository=_Repository(),
            settings=SimpleNamespace(ai_retrieval_candidate_k=12, ai_retrieval_top_k=8),
            prompt_provider=lambda: PROMPTS,
            query_logger=logs.append,
        )
        response = pipeline.answer(ChatRequest(question="Pháp bắt đầu xâm lược ở đâu, khi nào?"), user_id="u1")
        self.assertIn("Đà Nẵng", response.answer)
        self.assertEqual(response.retrieval.claim_verification_status, "supported")
        self.assertEqual(response.citations[0].chunk_id, "e1")
        self.assertEqual(logs[0]["userId"], "u1")


if __name__ == "__main__":
    unittest.main()
