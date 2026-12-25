use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;
use thiserror::Error;

use crate::protocol::Protocol;

#[derive(Debug, Error)]
pub enum GatewayError {
    #[error("unauthorized: {0}")]
    Unauthorized(String),

    #[error("bad request: {0}")]
    BadRequest(String),

    #[error("previous response not found: {0}")]
    PreviousResponseNotFound(String),

    #[error("not found: {0}")]
    NotFound(String),

    #[error("payload too large: {0}")]
    PayloadTooLarge(String),

    #[error("service busy: {0}")]
    Busy(String),

    #[error("upstream error ({status}): {message}")]
    Upstream { status: u16, message: String },

    #[error("internal error: {0}")]
    Internal(String),
}

impl GatewayError {
    pub fn status_code(&self) -> StatusCode {
        match self {
            Self::Unauthorized(_) => StatusCode::UNAUTHORIZED,
            Self::BadRequest(_) | Self::PreviousResponseNotFound(_) => StatusCode::BAD_REQUEST,
            Self::NotFound(_) => StatusCode::NOT_FOUND,
            Self::PayloadTooLarge(_) => StatusCode::PAYLOAD_TOO_LARGE,
            Self::Busy(_) => StatusCode::SERVICE_UNAVAILABLE,
            Self::Upstream { status, .. } => {
                StatusCode::from_u16(*status).unwrap_or(StatusCode::BAD_GATEWAY)
            }
            Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    pub fn error_type(&self) -> &'static str {
        match self {
            Self::Unauthorized(_) => "authentication_error",
            Self::BadRequest(_) | Self::PreviousResponseNotFound(_) => "invalid_request_error",
            Self::NotFound(_) => "not_found_error",
            Self::PayloadTooLarge(_) => "invalid_request_error",
            Self::Busy(_) => "overloaded_error",
            Self::Upstream { .. } => "api_error",
            Self::Internal(_) => "server_error",
        }
    }

    pub fn error_code(&self) -> Option<&'static str> {
        match self {
            Self::PreviousResponseNotFound(_) => Some("previous_response_not_found"),
            Self::Unauthorized(_) => Some("invalid_api_key"),
            Self::Busy(_) => Some("server_busy"),
            _ => None,
        }
    }

    pub fn into_protocol_response(self, protocol: Protocol) -> Response {
        let status = self.status_code();
        let message = self.to_string();
        let err_type = self.error_type();
        let err_code = self.error_code();

        let body = match protocol {
            Protocol::Anthropic => json!({
                "type": "error",
                "error": {
                    "type": err_type,
                    "message": message,
                }
            }),
            Protocol::Chat | Protocol::Responses => {
                let mut err_obj = json!({
                    "type": err_type,
                    "message": message,
                });
                if let Some(code) = err_code {
                    err_obj["code"] = json!(code);
                }
                if matches!(self, Self::PreviousResponseNotFound(_)) {
                    err_obj["param"] = json!("previous_response_id");
                }
                json!({ "error": err_obj })
            }
        };

        (status, Json(body)).into_response()
    }
}

impl IntoResponse for GatewayError {
    fn into_response(self) -> Response {
        self.into_protocol_response(Protocol::Chat)
    }
}
