import os
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Literal

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel

router = APIRouter(tags=["Авторизация"])
oauth2 = OAuth2PasswordBearer(
    tokenUrl="token",
    description="Войдите как user или admin. Удалять историю может только admin.",
)
_HASH_ENV = {"user": "AUTH_USER_HASH", "admin": "AUTH_ADMIN_HASH"}
_hasher = PasswordHasher()


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class AuthError(BaseModel):
    detail: str


AUTH_RESPONSES: dict[int | str, dict[str, Any]] = {
    401: {"model": AuthError, "description": "Неверные данные входа или токен"},
    503: {"model": AuthError, "description": "Авторизация не настроена"},
}
ADMIN_RESPONSES = {
    **AUTH_RESPONSES,
    403: {"model": AuthError, "description": "Нужны права администратора"},
}


def _secret() -> str:
    secret = os.getenv("JWT_SECRET", "")
    if len(secret.strip().encode()) < 32:
        raise HTTPException(503, "Авторизация не настроена")
    return secret


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(401, detail, headers={"WWW-Authenticate": "Bearer"})


@router.post(
    "/token",
    summary="Получить JWT на 30 минут",
    response_description="Токен для заголовка Authorization: Bearer <access_token>",
    responses=AUTH_RESPONSES,
)
def issue_token(
    form: Annotated[OAuth2PasswordRequestForm, Depends()], response: Response
) -> Token:
    """Введите логин (user или admin) и пароль. В Swagger UI используйте Authorize."""
    try:
        password_hash = os.environ[_HASH_ENV[form.username]]
        _hasher.verify(password_hash, form.password)
    except (KeyError, InvalidHashError, VerificationError):
        raise _unauthorized("Неверный логин или пароль") from None

    expires = datetime.now(UTC) + timedelta(minutes=30)
    claims = {"sub": form.username, "exp": expires}
    response.headers["Cache-Control"] = "no-store"
    return Token(access_token=jwt.encode(claims, _secret(), algorithm="HS256"))


def require_user(token: Annotated[str, Depends(oauth2)]) -> str:
    try:
        claims = jwt.decode(
            token, _secret(), algorithms=["HS256"], options={"require": ["sub", "exp"]}
        )
    except jwt.InvalidTokenError:
        raise _unauthorized("Недействительный или просроченный токен") from None

    username = claims["sub"]
    if not isinstance(username, str) or username not in _HASH_ENV:
        raise _unauthorized("Неизвестный пользователь")
    return username


def require_admin(username: Annotated[str, Depends(require_user)]) -> None:
    if username != "admin":
        raise HTTPException(403, "Нужны права администратора")
