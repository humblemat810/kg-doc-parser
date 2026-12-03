"""Legacy direct-OCR compatibility entrypoints.

Current OCR execution, including Gemini, is runtime-backed through
``workflow_ingest``.  Keep this module only for historical Python callers.
"""

if True:
    import logging
    import os
    retry_failed_refine = False
    logger = logging.getLogger(__name__)
    logger.addHandler(logging.NullHandler())
    ocr_json_version = "0.1"
import base64
import json
import time
from collections.abc import Iterable, Iterator, Mapping
from typing import (
    Any,
    Literal,
    NotRequired,
    Protocol,
    Self,
    TypedDict,
    cast,
    runtime_checkable,
)

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import Runnable

from .llm_structured_output import build_structured_output_runnable
from .models import (
    NonText_box_2d,
    NonTextCluster,
    OCRClusterResponse,
    SplitPage,
    TextCluster,
    _meaningful_ordering_error,
)

try:
    from typing import TypeAlias
except ImportError:  # pragma: no cover
    from typing import TypeAlias

from kogwistar.llm_tasks.providers import SupportsStructuredOutput
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import (
    BaseModel,
    Field,
    model_validator,
)
from pydantic_extension.model_slicing import (
    DtoType,
    ModeSlicingMixin,
)
from pydantic_extension.model_slicing.mixin import DtoField

from .pdf2png import RawFileLoader
from .utils.langchain import GeminiCostCallbackHandler, get_gemini_callback_cost
from .workflow_ingest.providers import WorkflowProviderSettings, build_chat_model
from .workflow_ingest.sdk_boundary import raw_content
from .workflow_ingest.serialization import decode_json_object

PastCompatibleSplitPage: TypeAlias = SplitPage
JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]


@runtime_checkable
class _UsageMetadataCarrier(Protocol):
    usage_metadata: object


def _raw_usage_metadata(value: object) -> object | None:
    """Read optional provider usage without treating mappings as SDK messages."""

    if isinstance(value, _UsageMetadataCarrier):
        return value.usage_metadata
    return None


class StructuredOutputPayload(TypedDict):
    parsed: NotRequired[BaseModel | None]
    raw: NotRequired[object]
    parsing_error: NotRequired[object]


def _structured_output_payload(value: object) -> StructuredOutputPayload:
    if not isinstance(value, Mapping):
        raise TypeError("structured OCR output must be a mapping")
    payload: StructuredOutputPayload = {}
    parsed = value.get("parsed")
    if parsed is not None and not isinstance(parsed, BaseModel):
        raise TypeError("structured OCR output parsed value must be a model or null")
    payload["parsed"] = parsed
    if "raw" in value:
        payload["raw"] = value["raw"]
    if "parsing_error" in value:
        payload["parsing_error"] = value["parsing_error"]
    return payload


def _build_ocr_llm(
    model_name: str,
    *,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> SupportsStructuredOutput:
    settings = WorkflowProviderSettings.from_env()
    spec = settings.ocr.model_copy(update={"model": model_name})
    return build_chat_model(spec, callbacks=callbacks)


def get_page_json(folder_path: str, page_num: int) -> JsonObject:
    with open(os.path.join(folder_path, 'page_'+str(page_num)+'.json'), 'r') as f:
        file_json_raw = json.load(f)
    return decode_json_object(file_json_raw, label="OCR page JSON")


def regen_page(file_json_raw: Mapping[str, JsonValue], use_raw: bool) -> JsonObject:
        # add compatible to union if want to compatible with past models
    """regen from json returned by SplitPage.to_doc(), can be view as SplitPage.FromJson(filepath)"""
    p = PastCompatibleSplitPage.model_validate(file_json_raw)
    if use_raw:
        return p.dump_supercede_parse()
    try:
        res = p.to_doc()
    except:
        raise
    return res


def regen_doc(folder_path: str, use_raw: bool = False) -> list[JsonObject]:
    pages_nums = sorted((int(i.rsplit(".json",1)[0].split("page_",1)[1]) for i in os.listdir(folder_path) if i.endswith('.json') and i.startswith("page_")))
    pages = []
    split_pages = []
    for pn in pages_nums:
        try:
            pages.append(get_page_json(folder_path, pn))
            split_pages.append(regen_page(pages[-1], use_raw = use_raw))
        except Exception:
            print(f'error at page {pn}')
            print(f'in file {folder_path}')
            logger.error(f'error at page {pn}')
            logger.error(f'in file {folder_path}')
            raise
    
    # pages = map( partial(get_page_json, folder_path= folder_path), pages_nums)
    # split_pages = map(regen_page, pages)
    full_doc = list(split_pages)
    return full_doc

class box_2d(BaseModel):
    box_2d: list[int] = Field(description = 'box y min, x min, y max and x max')
    label : str = Field(description = 'text in the box')
    id: int  = Field(description = 'id of the text box in the page, autoincrement from 0')   
class RawOCRResponse(BaseModel):
    """id/ cluster number must be all unique, for example, one of the ocr boxes_2d used id='1', 
    the first image box id (cluster numebr) will be '2', the next signature will be '3' """
    boxes_2d : list[box_2d] = Field(description = 'ocr text response, description of x min, y min, xmax and y max. Share id uniqueness with all non-ocr blocs')
    non_text_objects:  DtoType[list[NonText_box_2d]] = Field(description="the non-OCR object results. Share cluster number uniqueness with OCR texts in box2d. "
                                                             "For example, if box2d list takes id 1, 2, 4, 5, non_text_objects will take up 3, 6... etc")
    is_empty_page: DtoType[bool | None] = Field(default = False, description="true if the whole page is empty without recognisable text.")
    printed_page_number: DtoType[str | None] = Field(description='the page number identified from OCR texts, can be in form of roman numerals such as "i", "ii", "iii", "iv"...; ' 
                    'Arabic numeral such as 1, 2, 3... or letter such as "a", "b", "c"...\n'
                    'Sometimes the are surrounded by symbols such as "- 1 -", "- 2 -"'
                    r"Can be null/none if there is no page order assigned and printed and found in the scanned texts. Do not assign page number. Only use page number found.")
    meaningful_ordering : DtoType[list[int]] = Field(description="The authoritative reading order of all text and non-text clusters, from first to last meaningful item. Must contain every cluster number exactly once and no others. ")
    page_x_min : DtoType[float]=Field(description='the page x min in pixel coordinate. ')
    page_x_max : DtoType[float]=Field(description='the page x max in pixel coordinate. ')
    page_y_min : DtoType[float]=Field(description='the page y min in pixel coordinate. ')
    page_y_max : DtoType[float]=Field(description='the page y max in pixel coordinate. ')
    estimated_rotation_degrees : DtoType[float]=Field(description='the page estimated rotation degree using right hand rule. ')
    incomplete_words_on_edge: DtoType[bool] = Field(description='If there is any text being incomplete due to the scan does not scan the edges properly. ')
    incomplete_text: DtoType[bool]  = Field(description='Any incomplete text')
    data_loss_likelihood: DtoType[float] = Field(description='The likelihood (range from 0.0 to 1.0 inclusive) that the page has lost information by missing the scan data on the edges of the page.' )
    scan_quality: DtoType[Literal['low', 'medium', 'high']] = Field(description='The image quality of the scan. All qualities exclude signatures. '
                                                                                      '"low", "medium" or "high". '
                                'low: text barely legible. medium: Legible with non smooth due to pixelation. high: texts are easily and highly identifiable. ' )
    contains_table: DtoType[bool] = Field(description='Whether this page contains table. ')
    # is_signature_page: DtoType[bool]  = Field(description='Whether this page contains signature. Must agree with signature_blocks')
    # signature_blocks : DtoType[list[SignatureInfo]] = Field(default = [], 
    #                                                         description="The text cluster that belongs to signatory/signature (if any). "
    #                                                         "Indicate whether it is signed or unsigned signatory. "
    #                                                         "Share id uniqueness with OCR text boxes_2d. ")
    
    @model_validator(mode='after')
    def check_cluster_meaningful_ordering_agreement(self) -> Self:
        all_clusters = self.boxes_2d + self.non_text_objects
        if bool(self.is_empty_page) == (len(all_clusters) > 0):
            raise ValueError(
                f"is_empty_page value {self.is_empty_page} disagree with OCR clusters "
                f"len={len(all_clusters)}"
            )
        all_ids = [item.id for item in all_clusters]
        if len(all_ids) != len(set(all_ids)):
            raise ValueError(f"cluster number from non_text_objects block and boxes_2d must be ALL distinct. overlap ids {set(all_ids)}")
        all_ids_set = set(all_ids)
        if len(self.meaningful_ordering) != len(all_ids_set) or set(self.meaningful_ordering) != all_ids_set:
            raise ValueError(_meaningful_ordering_error(all_ids_set, self.meaningful_ordering))
        return self


class OCRMetaResponse(BaseModel):
    "meatada of an OCR page"
    printed_page_number: DtoType[str | None] = Field(description='the page number identified from OCR texts, can be in form of roman numerals such as "i", "ii", "iii", "iv"...; ' 
                                    'Arabic numeral such as 1, 2, 3... or letter such as "a", "b", "c"...\n'
                                    'Sometimes the are surrounded by symbols such as "- 1 -", "- 2 -"'
                                    r"Can be null/none if there is no page order assigned and printed and found in the scanned texts. Do not assign page number. Only use page number found.")
    
    page_x_min : DtoType[float]=Field(description='the page x min in pixel coordinate. ')
    page_x_max : DtoType[float]=Field(description='the page x max in pixel coordinate. ')
    page_y_min : DtoType[float]=Field(description='the page y min in pixel coordinate. ')
    page_y_max : DtoType[float]=Field(description='the page y max in pixel coordinate. ')
    estimated_rotation_degrees : DtoType[float]=Field(description='the page estimated rotation degree using right hand rule. ')
    incomplete_words_on_edge: DtoType[bool] = Field(description='If there is any text being incomplete due to the scan does not scan the edges properly. ')
    incomplete_text: DtoType[bool]  = Field(description='Any incomplete text')
    data_loss_likelihood: DtoType[float] = Field(description='The likelihood (range from 0.0 to 1.0 inclusive) that the page has lost information by missing the scan data on the edges of the page.' )
    scan_quality: DtoType[Literal['low', 'medium', 'high']] = Field(description='The image quality of the scan. All qualities exclude signatures. '
                                                                                    '"low", "medium" or "high". '
                                'low: text barely legible. medium: Legible with non smooth due to pixelation. high: texts are easily and highly identifiable. ' )
    contains_table: DtoType[bool] = Field(description='Whether this page contains table. ')
class OCRClusterResponseMetaless(ModeSlicingMixin, BaseModel):
    "response of OCR once meta is quickly skimmed/ determined in separate run"
    OCR_text_clusters: DtoType[list[TextCluster]] = Field(description="the OCR text results.")
    non_text_objects:  DtoType[list[NonText_box_2d]] = Field(description="the non-OCR object results. Share cluster number uniqueness with OCR texts. ")
    printed_page_number: DtoType[str | None] = Field(description='the page number identified from OCR texts, can be in form of roman numerals such as "i", "ii", "iii", "iv"...; ' 
                                    'Arabic numeral such as 1, 2, 3... or letter such as "a", "b", "c"...\n'
                                    'Sometimes the are surrounded by symbols such as "- 1 -", "- 2 -"'
                                    r"Can be null/none if there is no page order assigned and printed and found in the scanned texts. Do not assign page number. Only use page number found.")
    meaningful_ordering : DtoType[list[int]] = Field(description="The authoritative reading order of the identified text clusters, from first to last meaningful item. Must contain every OCR_text cluster number exactly once and no others. ")
class RawOCRResponseMetaless(ModeSlicingMixin, BaseModel):
    boxes_2d : list[box_2d] = Field(description = 'description of x min, y min, xmax and y max')
    non_text_objects:  DtoType[list[NonText_box_2d]] = Field(description="the non-OCR object results. Share cluster number uniqueness with OCR texts. ")
    printed_page_number: DtoType[str | None] = Field("",description='the page number identified from OCR texts, can be in form of roman numerals such as "i", "ii", "iii", "iv"...; ' 
                                    'Arabic numeral such as 1, 2, 3... or letter such as "a", "b", "c"...\n'
                                    'Sometimes the are surrounded by symbols such as "- 1 -", "- 2 -"'
                                    r"Can be null/none if there is no page order assigned and printed and found in the scanned texts. Do not assign page number. Only use page number found.")
    meaningful_ordering : DtoType[list[int]] = Field(description="The authoritative reading order of every text and non-text cluster, from first to last meaningful item. Must contain every cluster number exactly once and no others. ")

def _raw_content(value: object) -> object | None:
    """Extract raw SDK content without pretending it is a parsed OCR model."""
    return raw_content(value)


def get_first_round_response(
    draft_responses: dict[str, str],
    llm: SupportsStructuredOutput,
    model_name: str,
    cb: BaseCallbackHandler,
    messages: list[BaseMessage],
    sys_message: BaseMessage,
    img_message: BaseMessage,
    usage_metadata: list[object],
) -> OCRClusterResponse | None:
    
                    chain = build_structured_output_runnable(llm, RawOCRResponse, include_raw=True)
                    before_parse = cast(Runnable, chain.steps[0])
                    after_parse = cast(Runnable, chain.steps[1])
                    raw_response = before_parse.invoke(messages, config={"callbacks": [cb]}
                                            )
                    
                    
                    usage_metadata.append(_raw_usage_metadata(raw_response))
                    response_with_raw = _structured_output_payload(after_parse.invoke(raw_response))
                    response: RawOCRResponse | OCRClusterResponse | None
                    parsed_response = response_with_raw.get('parsed')
                    response1 = parsed_response if isinstance(parsed_response, RawOCRResponse) else None
                    parsing_error = response_with_raw.get('parsing_error')
                    if response1 is None:
                        
                        try:
                            raw = _raw_content(response_with_raw.get('raw'))
                            payload = raw[0].get('text') if isinstance(raw, list) and raw and isinstance(raw[0], dict) else raw
                            if not isinstance(payload, (str, bytes, bytearray)):
                                raise TypeError("raw OCR response did not contain JSON text")
                            temp = json.loads(payload)
                            response1 = RawOCRResponse.model_validate(temp)
                            
                        except Exception:
                            pass
                    if response1 is not None:
                        response = RawOCRResponse_to_OCRClusterResponse(response1)
                    else:
                        response = response1
                    if (response is None) or parsing_error:
                        
                        sys_message_2 = sys_message.model_copy(deep = True)
                        class OCRDraftResponse(BaseModel):
                            text: str = Field(description = "OCR identified text with layout")
                        draft_value = build_structured_output_runnable(
                            llm, OCRDraftResponse, include_raw=True
                        ).invoke(messages)
                        ocr_draft_response = (
                            draft_value if isinstance(draft_value, OCRDraftResponse) else None
                        )
                        if (ocr_draft_response is not None) and (ocr_draft_response.text is not None) and ocr_draft_response.text != "":
                            draft_responses[model_name] = ocr_draft_response.text
                        sys_message_2.content += ("If your internal OCR fails. Focus on table parsing mode because my error analysis modes often show that the failing OCR pages are usually highly complicated tables. "
                                                 f"Try to put in as much data as possible given all text found by simple OCR for your reference:```{ocr_draft_response.text}```"  if ocr_draft_response else"")
                        response_with_raw = _structured_output_payload(
                            build_structured_output_runnable(
                                llm, RawOCRResponse, include_raw=True
                            ).invoke([sys_message, img_message])
                        )
                        raw_ocr_response : None | RawOCRResponse= None
                        parsed_retry = response_with_raw.get('parsed')
                        if isinstance(parsed_retry, RawOCRResponse):
                            raw_ocr_response = parsed_retry
                        else:
                            try:
                                raw = _raw_content(response_with_raw.get('raw'))
                                if not isinstance(raw, (str, bytes, bytearray)):
                                    raise TypeError("raw OCR response did not contain JSON text")
                                raw_ocr_response = RawOCRResponse.model_validate(json.loads(raw))
                            except Exception:
                                pass
                        if raw_ocr_response is not None:
                            response = RawOCRResponse_to_OCRClusterResponse(raw_ocr_response)
                        _raw = response_with_raw.get('raw')
                        parsing_error = response_with_raw.get('parsing_error')
                    return response
def validate_response_mutate_inplace(
    response: OCRClusterResponse | None,
    response_dict: dict[str, Any],
    image_file_path: str,
    model_name: str,
    page_file_name: str,
) -> SplitPage:
    
                    if response is None:
                        logger.error(f"LLM returned None as response, file name = {image_file_path}, {model_name=}")
                        raise(ValueError(f"LLM returned None as response, file name = {image_file_path}, {model_name=}"))
                    else:
                        if len(response.OCR_text_clusters) == 0 or len(''.join([c.text for c in response.OCR_text_clusters])) == 0:
                            logger.info(f'emptydoc by {model_name}')
                            if model_name != "gemini-2.5-pro": # only trust the verdict from newest advanced model if nothing detected.
                                raise Exception(f"Empty OCR Page error. No text detected at all by less advanced model {model_name}. "
                                                "Application only trust empty response from advanced model 'gemini-2.5-pro'")
                            else:
                                pass
                        else:
                                
                            pass
                        response_dict_local = response.model_dump()
                        response_dict_local['pdf_page_num'] = page_file_name.rsplit('.',1)[0].rsplit("_",1)[-1]
                        response_dict_local['metadata'] = {"ocr_model_name": model_name, "ocr_datetime" : time.time(), "ocr_json_version": str(ocr_json_version)}
                        response_dict_local['refined_version'] = None
                        sp= SplitPage.model_validate(response_dict_local)
                        if sp is None:
                            sp = SplitPage(**response_dict_local)
                        try:
                            sp.to_doc()
                            response_dict.update(response_dict_local)
                        except Exception as e:
                            logger.error(f"Generated json fail to reproduce doc, file name = {image_file_path}, {model_name=}")
                            logger.error(e)
                            sp.to_doc()
                            raise(ValueError(f"Generated json fail to reproduce doc, file name = {image_file_path}, {model_name=}"))
                        return sp
class TextBox(BaseModel):
    text: str = Field(description = 'identified text')
    bounding_box : list[int] = Field(description = 'Bounding box of identified text')
    id: int  = Field(description = 'id of the text box in the page, autoincrement from 0')
class NonTextObject(BaseModel):
    text: str = Field(description = 'identified non-OCR object')
    bounding_box : list[int] = Field(description = 'Bounding box of identified non-OCR object')
    id: int  = Field(description = 'id of the text box in the page, autoincrement from 0')
class TextBoxResponse(BaseModel):
    text_blocks: list[TextBox] = Field(description = "bounding boxes and text identified")
    non_text_blocks: list[NonTextObject] = Field(description = "bounding boxes and description of the object identified")
    meaningful_ordering : DtoType[list[int]] = Field(description="The authoritative reading order of every text and non-text block, from first to last meaningful item. Must contain every block ID exactly once and no others. ")
    printed_page_number: str = Field("",description='the page number identified')    
def RawOCRResponse_to_OCRClusterResponse(raw_response: RawOCRResponse | RawOCRResponseMetaless | TextBoxResponse) -> OCRClusterResponse:        
    temp = raw_response.model_dump()
    if isinstance(raw_response, TextBoxResponse):
        boxes_2d = temp.pop('text_blocks')
        non_text_objects = temp.pop('non_text_blocks')
        temp['OCR_text_clusters'] = [TextCluster.model_validate({"text" : i['text'],
                                                                 "bb_y_min" : i['bounding_box'][0],
                                                                 "bb_x_min" : i['bounding_box'][1],
                                                                 "bb_y_max" : i['bounding_box'][2],
                                                                 "bb_x_max" : i['bounding_box'][3],
                                                                 "cluster_number" : i['id']}) for i in boxes_2d]
        temp['non_text_objects'] = [NonTextCluster.model_validate({"description" : i['text'],
                                                                   "bb_y_min" : i['bounding_box'][0],
                                                                   "bb_x_min" : i['bounding_box'][1],
                                                                   "bb_y_max" : i['bounding_box'][2],
                                                                   "bb_x_max" : i['bounding_box'][3],
                                                                   "cluster_number" : i['id']}) for i in non_text_objects]
    else:
        boxes_2d = temp.pop('boxes_2d')  # y min x min, y max x max
        non_text_objects = temp.pop('non_text_objects')
        temp['OCR_text_clusters'] = [TextCluster.model_validate({"text" : i['label'],
                                                                 "bb_y_min" : i['box_2d'][0],
                                                                 "bb_x_min" : i['box_2d'][1],
                                                                 "bb_y_max" : i['box_2d'][2],
                                                                 "bb_x_max" : i['box_2d'][3],
                                                                 "cluster_number" : i['id']}) for i in boxes_2d]
        temp['non_text_objects'] = [NonTextCluster.model_validate({"description" : i.get('label', i['description']),
                                                                   "bb_y_min" : i['box_2d'][0],
                                                                   "bb_x_min" : i['box_2d'][1],
                                                                   "bb_y_max" : i['box_2d'][2],
                                                                   "bb_x_max" : i['box_2d'][3],
                                                                   "cluster_number" : i['id']}) for i in non_text_objects]
    temp.setdefault('is_empty_page', not bool(temp['OCR_text_clusters'] or temp['non_text_objects']))
    temp.setdefault('printed_page_number', None)
    temp.setdefault('page_x_min', 0.0)
    temp.setdefault('page_x_max', 0.0)
    temp.setdefault('page_y_min', 0.0)
    temp.setdefault('page_y_max', 0.0)
    temp.setdefault('estimated_rotation_degrees', 0.0)
    temp.setdefault('incomplete_words_on_edge', False)
    temp.setdefault('incomplete_text', False)
    temp.setdefault('data_loss_likelihood', 0.0)
    temp.setdefault('scan_quality', 'medium')
    temp.setdefault('contains_table', False)
    temp.setdefault('spatial_accuracy', 'region')
    temp['unresolved_item_count'] = 0
    temp['source_item_count'] = len(temp['OCR_text_clusters']) + len(temp['non_text_objects'])
    return OCRClusterResponse.model_validate(temp)
def final_resort(draft_responses: dict[str, str], messages: list[BaseMessage], page_file_name: str, model_name: str, image_file_path: str, cb: BaseCallbackHandler) -> None:
                        """
        One day gemini suddenly cannot run but return a totally different schema, ad hoc code fix to fit the transformed schema and
        break down document reading into 2 tasks, namely meta and ocr and non ocr recognition
    """
                        max_v = ""
                        for k, v in draft_responses.items():
                            if len(v) > len(max_v):
                                max_v = v
                        earlier_partial_ocr = draft_responses.get("gemini-2.5-pro") or draft_responses.get("gemini-2.5-flash") or max_v
                        llm = _build_ocr_llm("gemini-2.5-pro", callbacks=[cb])

                        ocr_meta_response: OCRMetaResponse| None =cast (OCRMetaResponse | None , build_structured_output_runnable(llm, OCRMetaResponse, include_raw=True).invoke(messages[:2]))
                        if ocr_meta_response is None:
                            raise Exception("model capability cannot even skim meta coarse level information")
                        metadata = [SystemMessage("Earlier steps has already determined the metadata about this document: \n\n" + str(ocr_meta_response.model_dump()))]
                        has_error = False
                        try:
                            response2:RawOCRResponseMetaless | None= cast(RawOCRResponseMetaless | None, 
                                                                          build_structured_output_runnable(llm, RawOCRResponseMetaless, include_raw=True).invoke(messages[:2] + metadata))
                            if response2 is None:
                                has_error = True
                            else:
                                response = RawOCRResponse_to_OCRClusterResponse(response2)
                        except Exception as _e:
                            has_error = True
                        if has_error:
                            # retry only
                            try:
                                response3:TextBoxResponse | None = cast (TextBoxResponse | None , build_structured_output_runnable(llm, TextBoxResponse, include_raw=True).invoke(messages[:2]))
                                if response3 is None:
                                    has_error = True
                                    raise(Exception("error when trying TextBoxResponse"))
                                else:
                                    response = RawOCRResponse_to_OCRClusterResponse(response3)

                                    response_payload = response.model_dump()
                                    response_payload.update(ocr_meta_response.model_dump())
                                    coered_response = OCRClusterResponse.model_validate(response_payload)
                            except Exception as _e:
                                try:
                                    coered_response = OCRClusterResponse(
                                                OCR_text_clusters = [TextCluster(text = earlier_partial_ocr, 
                                                                                bb_x_min  = ocr_meta_response.page_x_min, 
                                                                                bb_y_min = ocr_meta_response.page_y_min, 
                                                                                bb_x_max =ocr_meta_response.page_x_max, 
                                                                                bb_y_max =ocr_meta_response.page_y_max, 
                                                                                cluster_number = 0)],
                                                non_text_objects=[],
                                                meaningful_ordering = [0],
                                                printed_page_number = ocr_meta_response.printed_page_number,
                                                page_x_min = ocr_meta_response.page_x_min,
                                                page_x_max = ocr_meta_response.page_x_max,
                                                page_y_min = ocr_meta_response.page_y_min,
                                                page_y_max = ocr_meta_response.page_y_max,
                                                estimated_rotation_degrees = ocr_meta_response.estimated_rotation_degrees,
                                                incomplete_words_on_edge =  ocr_meta_response.incomplete_words_on_edge,
                                                incomplete_text = ocr_meta_response.incomplete_text,
                                                data_loss_likelihood = ocr_meta_response.data_loss_likelihood,
                                                scan_quality = ocr_meta_response.scan_quality,
                                                contains_table = ocr_meta_response.contains_table,
                                                unresolved_item_count=0,
                                                source_item_count=1,
                                            )
                                    response_dict = coered_response.model_dump()
                                    response_dict['pdf_page_num'] = page_file_name.rsplit('.',1)[0].rsplit("_",1)[-1]
                                    response_dict['metadata'] = {"ocr_model_name": model_name, "ocr_datetime" : time.time(), "ocr_json_version": str(ocr_json_version)}
                                    response_dict['refined_version'] = None
                                    
                                    sp= SplitPage.model_validate(response_dict)
                                    if sp is None:
                                        sp = SplitPage(**response_dict)
                                    try:
                                        sp.to_doc()
                                    except Exception as _e:
                                        raise Exception("Validation error response_dict cannot be validate into SplitPage")
                                except  Exception as _e:
                                    raise(ValueError(f"All LLM failed and coercing final resort fail, file name = {image_file_path}"))
def TextBoxResponsePlusMetaResponse_to_OCRClusterResponse(raw_response: TextBoxResponse, meta_response: OCRMetaResponse) -> OCRClusterResponse:

        
    temp = meta_response.model_dump()
    temp.update(raw_response.model_dump())
    text_blocks = temp.pop('text_blocks')  # y min x min, y max x max
    temp['OCR_text_clusters'] = [TextCluster.model_validate({"text" : i['text'], 
                                                             "bb_y_min" : i['bounding_box'][0],
                                                             "bb_x_min" : i['bounding_box'][1],
                                                             "bb_y_max" : i['bounding_box'][2],
                                                             "bb_x_max" : i['bounding_box'][3],
                                                             "cluster_number" : i['id']}) for i in text_blocks]
    non_text_blocks = temp.pop('non_text_blocks')
    temp['non_text_objects'] = [NonTextCluster.model_validate({"description" : i['text'],
                                                             "bb_y_min" : i['bounding_box'][0],
                                                             "bb_x_min" : i['bounding_box'][1],
                                                             "bb_y_max" : i['bounding_box'][2],
                                                             "bb_x_max" : i['bounding_box'][3],
                                                             "cluster_number" : i['id']}) for i in non_text_blocks]
    temp.setdefault('spatial_accuracy', 'region')
    temp['unresolved_item_count'] = 0
    temp['source_item_count'] = len(temp['OCR_text_clusters']) + len(temp['non_text_objects'])
    return OCRClusterResponse.model_validate(temp)
def refine_image_response(
    ok2: bool,
    response_dict: dict[str, Any],
    outfile_name: str,
    image_file_path: str,
    model_names: list[str],
    cb: GeminiCostCallbackHandler,
) -> bool:
    
        # if allow_page_refine and (not preexisting):
            if not response_dict:
                with open(outfile_name, 'r') as f:
                    response_dict = json.load(f)
            if response_dict.get('refined_pipeline_run'):
                return False
            if not retry_failed_refine and response_dict.get("refined_pipeline_failed_reason") is not None:
                return False
            cb.total_input_tokens = response_dict['usage_metadata']["input_tokens"]
            cb.total_output_tokens = response_dict['usage_metadata']["output_tokens"]
            cb.total_cost = response_dict['usage_metadata']["total_cost"]
            cb.usage_history = response_dict['usage_metadata']["usage_history"]
            i_model = [i for i, n in enumerate(model_names) if n.startswith('gemini-2.5')][0]
            error_messages = []
            refined = False
            while not ok2:
                refined = False
                try:
                    
                    model_name = model_names[i_model]
                    if "flash-lite" in model_name:
                        i_model += 1
                        if i_model >= min(len(model_names), 20):
                            logger.error(f"All LLM returned None as response, file name = {image_file_path}")
                            raise(ValueError(f"All LLM returned None as response, file name = {image_file_path}"))
                        continue
                    llm = _build_ocr_llm(model_name, callbacks=[cb])

                    refined = refine_table_ocr(response_dict, llm = llm, cb = cb, error_messages=error_messages)
                    ok2 = True
                except Exception as e:
                    from .utils.log import safe_format_exception
                    e_prompt = safe_format_exception(e)
                    error_message = SystemMessage("post process error raised:\n"
                                                    f"{e_prompt[-10000:]}"
                                                    )
                    error_messages.append(error_message)
                    i_model += 1
                    refined = False
                    response_dict['refined_pipeline_failed_reason'] = "all model exhaused"
                    if i_model >= min(len(model_names), 20):
                        logger.error(f"All LLM returned None as response, file name = {image_file_path}")
                        ok2 = True # it is still ok even not refined
                        # raise(ValueError(f"All LLM returned None as response, file name = {image_file_path}"))
                finally:
                    if refined:
                        response_dict['refined_version']['usage_metadata'] = cb.model_dump() # or usage_metadata
                        response_dict['refined_pipeline_run'] = True
                        with open(outfile_name, 'w') as f:
                            json.dump(response_dict, f)

                        print(response_dict)
            return refined            
def get_messages(image_file_path: str) -> tuple[SystemMessage, HumanMessage]:
    
            # Open the image in binary mode and read its content.
            with open(image_file_path, "rb") as image_file:
                image_bytes = image_file.read()

            # Base64-encode the binary data.
            encoded_bytes = base64.b64encode(image_bytes)

            # Convert the encoded bytes to a UTF-8 string (optional, if you need a string embedding)
            encoded_str = encoded_bytes.decode('utf-8')

            # Print the Base64-encoded string.
            #print(encoded_str)
            sys_message = SystemMessage("You are a helpful raw document AI that does OCR (Optical Character Reading) that focus on extracting raw document meta. "
                                        "You must include spatial arrangement in the responded text. You must include bounding boxes locations x min, x max, y min and y max."
                                        "The user provided image may contain partial document or some lost information on the edges. Try to recover as much information as possible. "
                                        "The user provided image may contain paragraphs, figures or tables. Coerce your result to comply with the required json output format. "
                                        # "If some error messages already found in other attempts, try to focus on parsing complicated tables. Remove watermarks. "
                                        )
            img_message = HumanMessage(
            content=[
                {"type": "text", "text": "find all text in the attached png file. "
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encoded_str}"},
                },
                ],
            )
            return sys_message, img_message
def ocr_single_image(
    gemini_key: str,
    page_file_name: str,
    file_name: str,
    folder: str,
    model_retry_priority_list: None | list[str],
    exist_behavior: Literal["ok", "skip", "raise", "rerun"] = "skip",
) -> None:
    ok2 = False # stage 2 ok
    outfile_name = os.path.join(folder,file_name, page_file_name.rsplit('.',1)[0] + '.json')
    if os.path.exists(outfile_name):
        if exist_behavior in ["ok", 'rerun']:
            pass
        elif exist_behavior == "skip":
            pass
            # return
        else:
            raise( PermissionError(f"output file {outfile_name} exists"))

    if not gemini_key.startswith("AIza"):
        raise ValueError("gemini_key must be a Google AI API key")
    model_names = model_retry_priority_list or [# "gemini-2.0-flash", "gemini-2.0-flash-lite", 
                   "gemini-3-flash-preview", 
                   "gemini-2.5-flash", 
                   "gemini-2.5-flash-lite", "gemini-2.5-pro",
                #    "gemini-1.5-pro",
                   "gemini-2.5-pro-preview-05-06", "gemini-2.5-pro-preview-03-25", 
                     #"gemini-1.5-pro-latest",   deprecated
                     "gemini-2.5-flash-preview-05-20"#,  "gemini-1.5-flash"
                    #  "gemini-2.5-flash-preview-04-17",
                #    "gemini-1.5-pro-001", "gemini-1.5-pro-002", 
                   #"gemini-2.0-flash-thinking-exp-01-21",
                    #"gemini-1.5-flash", 
                    ]
    draft_responses = {}
    ok = False
    i_model = 0
    usage_metadata = []
    response_dict: dict = {}
    image_file_path: str = os.path.join(folder, file_name, page_file_name)
    with get_gemini_callback_cost() as cb:

        if os.path.exists(outfile_name) and exist_behavior == 'rerun' or not os.path.exists(outfile_name):
            sys_message, img_message = get_messages(image_file_path)
            messages = [sys_message, img_message]
            while not ok:
                model_name = model_names[i_model]
                try:
                    
                    llm = _build_ocr_llm(model_name, callbacks=[cb])
                    response: OCRClusterResponse | None = get_first_round_response(draft_responses, llm, model_name, cb, messages, sys_message, img_message, usage_metadata)
                    _sp = validate_response_mutate_inplace(response, response_dict, image_file_path, model_name, page_file_name)
                    ok = True
                    # chain_new_raw = llm.with_structured_output(RawOCRResponse, include_raw = True)
                except Exception as e:
                    from .utils.log import safe_format_exception
                    e_prompt = safe_format_exception(e)
                    error_message = SystemMessage("post process error raised:\n"
                                                    f"{e_prompt[-10000:]}"
                                                    )
                    messages.append(error_message)
                    i_model += 1
                    if i_model >= min(len(model_names), 20):
                        logger.error(f"All LLM returned None as response, file name = {image_file_path}")
                        final_resort(draft_responses, messages, page_file_name, model_name, image_file_path, cb)
                finally:
                    time.sleep(5)
            if not response_dict:
                raise RuntimeError("OCR response was not produced")
        
            response_dict['usage_metadata'] = cb.model_dump() # or usage_metadata
            with open(outfile_name, 'w') as f:
                json.dump(response_dict, f)
                ok2 = False
            print(response_dict)
        allow_page_refine = False
        if allow_page_refine:
            refined = refine_image_response(ok2, response_dict, outfile_name, image_file_path, model_names, cb)
            if refined:
                time.sleep(5)
   
OCRRefineResponse: TypeAlias = OCRClusterResponse[DtoField]
def refine_table_ocr(
    response_dict: dict[str, Any],
    llm: SupportsStructuredOutput,
    cb: BaseCallbackHandler,
    error_messages: list[BaseMessage],
) -> bool:
    if response_dict.get('refined_version'):
        return False
    else:
        response_dict['refined_version'] = None
    sp= SplitPage.model_validate(response_dict)
    if sp.refined_version:
        return False
    if not sp.contains_table:
        return False
    if len(sp.OCR_text_clusters) <5:
        return False
    system_prompt = SystemMessage("You are an OCR data organiser. Your job is to refine the user query that contains existing OCR raw text clusters to become meaningful. \n"
                                    "For example, if a table cell or grid is broken down into multiple rows and was classified into multiple cells, \n"
                                    "combine them all into a single meaningful text cluster. Keep metadata unchanged. Make sure no text is ever lost. \n"
                                    "Include all punctionations, typos. Keep spelling errors. You must retain the text from original documents. \n"
                                    "Beware that if an open quotation or open bracket is in one cluster and combine with another cluster, do keep those quotes or brackets.")
    cluster_prompt = HumanMessage(f"{sp}")
        
    # refine llm here\
    messages = [system_prompt, cluster_prompt] + error_messages
    max_attempt = 1 # nice to  have, reorganise
    for i in range(max_attempt):
        try:
            
            oc_refined_result: OCRRefineResponse
            _raw: str
            parsing_error: Exception
            temp: dict = cast(dict, build_structured_output_runnable(llm, OCRRefineResponse, include_raw=True).invoke(messages, config={"callbacks": [cb]}))
            (_raw, oc_refined_result, parsing_error) = (temp['raw'], temp['parsed'], temp['parsing_error'])
            if parsing_error:
                raise parsing_error
            text_before = [i.text for i in sp.OCR_text_clusters]
            text_after = ' '.join([i.text for i in oc_refined_result.OCR_text_clusters])
            from rapidfuzz import fuzz
            def get_threshold(text_before: str) -> int:
                if len(text_before) < 30:
                    threshold = 100
                elif len(text_before) < 60:
                    threshold = 98
                else:
                    threshold = 95
                return threshold
            is_preserved = [fuzz.partial_ratio(text_after, i) >= get_threshold(i) for i in text_before]
            lost_text = [i for i, preserved in zip(sp.OCR_text_clusters, is_preserved) if not preserved]
            ok = all(tf or (tc.text.strip() == "") for tf, tc in zip(is_preserved, sp.OCR_text_clusters))
            if not ok:
                raise ValueError(f"Some text or punctuations are lost through OCR text grouping, lost text = {lost_text}")
            response_dict['refined_version'] = oc_refined_result.model_dump()
            break
        except Exception as e:
            if i < max_attempt-1:
                messages.append(SystemMessage("error found: " + str(e)))
            else:
                raise
    sp= SplitPage.model_validate(response_dict)
    return True


def index_doc_group(doc_group_dumped: Mapping[str, Any]) -> dict[tuple[str, Any], Any]:
    doc_group_indexed = {(f,i['pdf_page_num']): i for f in doc_group_dumped['documents'] for i in  doc_group_dumped['documents'][f]}
    return doc_group_indexed
class Doc(BaseModel):
    file_full_path: str = Field(description = "file full path")
    pages: list[dict[str, Any]]  = Field(description = "pages")

class DocumentGroup(BaseModel):
    documents: dict[str, list[dict[str, Any]] | Doc] = Field(description="list of documents")
    def to_doc_group_indexed(self) -> dict[tuple[str, Any], Any]:
        doc_group = self.model_dump()
        doc_group_indexed = index_doc_group(doc_group)
        return doc_group_indexed
    @staticmethod
    def from_doc_folder(folder_path: str) -> "DocumentGroup":
        """ Assume the dir contains a list of folder with each folder with the filename
        each subfolder contains a list of pages

        Args:
            folder_path (_type_): _description_
        """
        dirs = os.listdir(folder_path)
        doc_group = {}
        for d in dirs:
            doc = regen_doc(os.path.join(folder_path, d)) 
            doc_group[d] = doc
        return DocumentGroup(**{"documents": doc_group})
def regen_doc_group(folder_path: str, use_raw: bool = False) -> DocumentGroup:
    """ Assume the dir contains a list of folder with each folder with the filename
    each subfolder contains a list of pages

    Args:
        folder_path (_type_): _description_
    """
    dirs = os.listdir(folder_path)
    doc_group = {}
    for d in dirs:
        doc = regen_doc(os.path.join(folder_path, d), use_raw = use_raw) 
        doc_group[d] = doc
    return DocumentGroup(**{"documents": doc_group})

try:
    from .utils.bounded_threadpool_executor import BoundedExecutor
except ImportError:  # pragma: no cover
    from .utils.bounded_threadpool_executor import BoundedExecutor


def get_legacy_loader_like(
    folder: str,
    allowed_relative_paths: Iterable[str] | None,
) -> Iterator[str]:
    
        
        # useful for old flat entry only
        directories = [entry for entry in os.listdir(folder) if os.path.isdir(os.path.join(folder, entry))]
        if allowed_relative_paths is None:
            if os.path.exists("allowed_file_name_OCR.txt"):
                import json
                with open("allowed_file_name_OCR.txt", 'r') as f:
                    allowed_files = json.load(f)
            else:
                allowed_files = directories
        else:
            # fix for non flat later cases tree structure
            allowed_files = allowed_relative_paths
        def local_loader() -> Iterator[str]:
            for root, dirs, files  in os.walk(folder):
                import pathlib
                if root==folder:
                    continue
                (pdf_folder, pdf_fname) = os.path.split(root)
                if str(pathlib.Path(root).relative_to(folder)) in allowed_files:
                    pass
                else:
                    continue
                if dirs != []:
                    continue
                for f in files:
                    page_file_name = f
                    if page_file_name.endswith('.png') and not os.path.exists(os.path.join(folder, pdf_fname, page_file_name.rsplit('.',1)[0] + ".json")):
                        pass
                    else:
                        continue
                    yield page_file_name
        return local_loader()


class OCRImageCallback(Protocol):
    """Callback contract for one page in the batch OCR adapter."""

    def __call__(
        self,
        gemini_key: str,
        page_file_name: str,
        *,
        file_name: str,
        folder: str,
        exist_behavior: Literal["ok", "skip", "raise", "rerun"],
        model_retry_priority_list: list[str] | None,
    ) -> None: ...

def batch_gemini_ocr_image(
    gemini_key: str,
    folder: str = "split_pages",
    exist_behavior: Literal["ok", "skip", "raise", "rerun"] = "skip",
    bounded_executor: BoundedExecutor | None = None,
    allowed_relative_paths: Iterable[str] | None = None,
    loader: RawFileLoader | None = None,
    ocr_callback: OCRImageCallback | None = None,
) -> None:
    # page_file_name = "page_1.png"
    # file_name = "EXL-00-HI-MSA01-2017.PDF"

    if loader:
        pdf_folder = loader.compare_root
        legacy_mode = False
        loader2 = loader
    else:
        legacy_mode = True
        
        loader2: Iterable = get_legacy_loader_like(folder, allowed_relative_paths)
    for f in loader2:
        import pathlib
        #print(f'start inspecting processing {f}')
        logging.info(f'start inspecting processing {f}')
        if legacy_mode:
            pdf_folder = folder
            page_file_name = pathlib.Path(f).parts[-1]
            pdf_fname = pathlib.Path(f).parts[-2]
        else:
            
            if hasattr(loader, "compare_root") and type(loader) is RawFileLoader:
                pdf_folder = str(pathlib.Path(os.path.join(loader.compare_root, f)).parent.parent)
                page_file_name = pathlib.Path(f).parts[-1]
                pdf_fname = pathlib.Path(f).parts[-2]
            else:
                raise Exception("Unreachable")
        if bounded_executor is None:
            (ocr_callback or ocr_single_image)(gemini_key, page_file_name, 
                                file_name=pdf_fname, 
                                folder=pdf_folder, 
                                exist_behavior=exist_behavior,
                                model_retry_priority_list=None)
        else:
            bounded_executor.submit(ocr_callback or ocr_single_image, 
                                        gemini_key, 
                                        page_file_name, 
                                        file_name=pdf_fname, 
                                        folder=pdf_folder, 
                                        exist_behavior=exist_behavior,
                                        model_retry_priority_list=None)
            time.sleep(2)
    if bounded_executor:
        bounded_executor.wait_for_all()
        bounded_executor.shutdown()
