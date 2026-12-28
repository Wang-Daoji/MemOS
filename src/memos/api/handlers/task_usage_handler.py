"""Handler for querying task token usage records."""

import math

from memos.api.product_models import (
    TaskUsageItem,
    TaskUsageListData,
    TaskUsageListRequest,
    TaskUsageListResponse,
)
from memos.log import get_logger
from memos.usage.store import get_task_usage_store


logger = get_logger(__name__)


def handle_list_task_usage(request: TaskUsageListRequest) -> TaskUsageListResponse:
    """Query task token usage records for the given project and filters.

    All parameter validation is done by ``TaskUsageListRequest`` so invalid input is
    rejected by FastAPI with HTTP 422 before reaching this handler. Storage errors are
    left to propagate to the global exception handler (HTTP 500).
    """
    filters = {
        "project_id": request.project_id,
        "task_type": request.task_type,
        "status": request.status,
        "start_time": request.start_time,
        "end_time": request.end_time,
        "model": request.model,
    }
    items, total = get_task_usage_store().query(filters, page=request.page, size=request.size)
    pages = math.ceil(total / request.size) if total else 0
    return TaskUsageListResponse(
        code=200,
        message="Task usage retrieved successfully",
        data=TaskUsageListData(
            current=request.page,
            size=request.size,
            total=total,
            pages=pages,
            items=[TaskUsageItem(**item) for item in items],
        ),
    )
