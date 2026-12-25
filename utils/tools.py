from typing import Any

import httpx
from langchain_core.runnables import RunnableConfig

BASE_URL = "https://mock-rest-api-pydx.onrender.com/"


class ToolError(Exception):
    pass


def handle_tool_error(error: ToolError) -> str:
    return str(error)


def _request_json(
    method: str,
    url: str,
    *,
    expected_status: int = 200,
    json_body: dict[str, Any] | None = None,
) -> Any:
    try:
        response = httpx.request(method, url, json=json_body, timeout=10.0)
    except httpx.TimeoutException as exc:
        raise ToolError("The upstream API timed out. Please try again.") from exc
    except httpx.RequestError as exc:
        raise ToolError(
            "Could not connect to the upstream API. Please try again."
        ) from exc

    if response.status_code != expected_status:
        raise ToolError(
            f"The upstream API returned HTTP {response.status_code}; "
            f"expected HTTP {expected_status}."
        )

    try:
        return response.json()
    except ValueError as exc:
        raise ToolError("The upstream API returned invalid JSON.") from exc


# ******************************      GET  STARTS    ******************************#


def get_users() -> list:
    """
    Fetches a list of users from the API and returns it as a list of dictionaries.

    Returns:
        list: A list of dictionaries, each containing user data.
    """
    url = BASE_URL + "users"
    return _request_json("GET", url)


def get_user_info(user_id: int) -> dict:
    """
    Fetches user data from a specified API endpoint and returns it as a dictionary.

    Returns:
        dict: A dictionary containing user data.
    """
    url = BASE_URL + f"users/{user_id}"
    return _request_json("GET", url)


def get_user_posts(user_id: int, only_count: bool = False) -> list:
    """
    Fetches posts made by a specific user from a specified API endpoint and returns them as a list.

    Returns:
        list: A list of dictionaries, each containing post data.
    """
    url = BASE_URL + f"posts?userId={user_id}"
    posts = _request_json("GET", url)
    if only_count:
        return {"total": len(posts)}
    return posts


def get_post_comments(post_id: int) -> list:
    """
    Fetches comments for a specific post from a specified API endpoint and returns them as a list.

    Returns:
        list: A list of dictionaries, each containing comment data.
    """
    url = BASE_URL + f"posts/{post_id}/comments"
    return _request_json("GET", url)


def get_user_todos(
    user_id: int, completed: bool = None, only_count: bool = False
) -> list:
    """
    Fetches todos for a specific user from a specified API endpoint and returns them as a list.

    Returns:
        list: A list of dictionaries, each containing todo data.
    """
    url = BASE_URL + f"todos?userId={user_id}"
    if completed is not None:
        url += f"&completed={completed}"
    todos = _request_json("GET", url)
    if only_count:
        return {
            "completed": len([todo for todo in todos if todo["completed"]]),
            "total": len(todos),
        }
    return todos


# ******************************      GET  ENDS    ******************************#


# ******************************      POST  STARTS    ******************************#


# create a post for a specific user
def _get_configured_user_id(config: RunnableConfig) -> int:
    configurable = config.get("configurable", {})
    configured_user_id = configurable.get("user_id")
    if configured_user_id is None:
        raise ToolError("The configured user ID is missing.")

    try:
        user_id = int(configured_user_id)
    except (TypeError, ValueError) as exc:
        raise ToolError("The configured user ID must be an integer.") from exc
    return user_id


def create_post(user_id: int, title: str, body: str) -> dict:
    """
    Creates a new post for a specific user.

    Args:
        user_id (int): The ID of the user for whom the post is being created.
        title (str): The title of the post.
        body (str): The body of the post.

    Returns:
        dict: A dictionary containing the created post data.
    """
    url = BASE_URL + "posts"
    return _request_json(
        "POST",
        url,
        expected_status=201,
        json_body={"userId": user_id, "title": title, "body": body},
    )


def create_user_todo(
    title: str,
    completed: bool = False,
    *,
    config: RunnableConfig,
) -> dict:
    """Create a todo for the user configured when the agent was started."""
    user_id = _get_configured_user_id(config)

    url = BASE_URL + f"users/{user_id}/todos"
    return _request_json(
        "POST",
        url,
        expected_status=201,
        json_body={
            "userId": user_id,
            "title": title,
            "completed": completed,
        },
    )


def update_user_todo(
    todo_id: int,
    title: str | None = None,
    completed: bool | None = None,
    *,
    config: RunnableConfig,
) -> dict:
    """Update todo what configured user asked to update"""
    if title is None and completed is None:
        raise ToolError("Provide a new title or completion status.")

    user_id = _get_configured_user_id(config)
    url = BASE_URL + f"todos/{todo_id}"
    todo = _request_json("GET", url)

    if not isinstance(todo, dict) or todo.get("userId") != user_id:
        raise ToolError("Todo not found for the configured user.")

    body = {"userId": user_id}
    if title is not None:
        body["title"] = title
    if completed is not None:
        body["completed"] = completed

    return _request_json("PATCH", url, expected_status=200, json_body=body)


TOOLS = [
    get_users,
    get_user_info,
    get_user_posts,
    get_post_comments,
    get_user_todos,
    create_post,
    create_user_todo,
    update_user_todo,
]

SENSITIVE_TOOLS = ["create_post", "create_user_todo", "update_user_todo"]
