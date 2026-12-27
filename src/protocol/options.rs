use serde_json::{Map, Value, json};

use crate::error::GatewayError;
use crate::ir::{GenerationOptions, ToolChoice, ToolDef};

use super::Protocol;

pub fn parse(
    obj: &Map<String, Value>,
    protocol: Protocol,
) -> Result<(GenerationOptions, Option<u32>), GatewayError> {
    let mut options = GenerationOptions::default();
    let limit = match protocol {
        Protocol::Responses => obj.get("max_output_tokens"),
        Protocol::Chat => obj
            .get("max_completion_tokens")
            .or_else(|| obj.get("max_tokens")),
        Protocol::Anthropic => obj.get("max_tokens"),
    };
    let max_tokens = limit
        .filter(|v| !v.is_null())
        .map(|v| {
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|n| *n > 0)
                .ok_or_else(|| {
                    GatewayError::BadRequest("output token limit must be a positive integer".into())
                })
        })
        .transpose()?;
    options.include_usage = obj
        .get("stream_options")
        .and_then(|s| s.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if let Some(stop) = obj
        .get("stop_sequences")
        .or_else(|| obj.get("stop"))
        .filter(|v| !v.is_null())
    {
        let stops = if stop.is_string() {
            json!([stop])
        } else {
            stop.clone()
        };
        let stops: Vec<String> = serde_json::from_value(stops)
            .map_err(|_| GatewayError::BadRequest("expected stop strings".into()))?;
        if stops.iter().any(String::is_empty) {
            return Err(GatewayError::BadRequest(
                "expected non-empty stop strings".into(),
            ));
        }
        options.stop_sequences = stops;
    }
    let choice = obj.get("tool_choice").filter(|v| !v.is_null());
    let kind = match choice {
        None => "auto",
        Some(value) => value
            .as_str()
            .or_else(|| value["type"].as_str())
            .unwrap_or(""),
    };
    options.serial_tools = match obj.get("parallel_tool_calls") {
        Some(Value::Bool(parallel)) => !*parallel,
        None | Some(Value::Null) => choice.is_some_and(|v| v["disable_parallel_tool_use"] == true),
        _ => {
            return Err(GatewayError::BadRequest(
                "parallel_tool_calls must be boolean".into(),
            ));
        }
    };
    options.tool_choice = match kind {
        "none" => ToolChoice::None,
        "auto" => ToolChoice::Auto,
        "required" | "any" => ToolChoice::Required,
        "tool" | "function" => {
            let name = choice
                .and_then(|v| {
                    v["name"]
                        .as_str()
                        .or_else(|| v["function"]["name"].as_str())
                })
                .filter(|s| !s.is_empty())
                .ok_or_else(|| GatewayError::BadRequest("missing tool name".into()))?;
            ToolChoice::Named(name.to_string())
        }
        _ => return Err(GatewayError::BadRequest("unsupported tool_choice".into())),
    };
    let format = match protocol {
        Protocol::Chat => obj.get("response_format"),
        Protocol::Anthropic => obj.get("output_config").and_then(|c| c.get("format")),
        Protocol::Responses => obj.get("text").and_then(|v| v.get("format")),
    };
    if let Some(fmt) = format.filter(|v| !v.is_null() && v["type"] != "text") {
        let schema = match fmt["type"].as_str() {
            Some("json_schema") => fmt
                .get("json_schema")
                .unwrap_or(fmt)
                .get("schema")
                .filter(|v| v.is_object())
                .cloned()
                .ok_or_else(|| GatewayError::BadRequest("missing JSON schema".into()))?,
            Some("json_object") => json!({"type":"object"}),
            _ => return Err(GatewayError::BadRequest("unsupported output format".into())),
        };
        options.output_schema = Some(schema);
    }
    Ok((options, max_tokens))
}

impl GenerationOptions {
    pub fn apply_tools(&self, tools: &mut Vec<ToolDef>) -> Result<(), GatewayError> {
        match &self.tool_choice {
            ToolChoice::Auto => return Ok(()),
            ToolChoice::None => {
                tools.clear();
                return Ok(());
            }
            ToolChoice::Named(name) => tools.retain(|t| t.name == *name),
            ToolChoice::Required => {}
        }
        if tools.is_empty() {
            return Err(GatewayError::BadRequest(
                "tool_choice requires a matching function".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{anthropic, chat};

    #[test]
    fn shared_options_and_validation() {
        let request=chat::parse_request_value(json!({
            "model":"claude-test","messages":[],"max_completion_tokens":300,
            "stream_options":{"include_usage":true},
            "stop":"done","tool_choice":{"type":"function","function":{"name":"read"}},
            "tools":[{"function":{"name":"read"}},{"function":{"name":"edit"}}],
            "parallel_tool_calls":false,
            "response_format":{"type":"json_schema","json_schema":{"name":"test","schema":{"type":"object"}}}
        }),"scope".into(),None).unwrap();
        assert_eq!(request.tools.len(), 1);
        assert_eq!(request.tools[0].name, "read");
        assert!(request.options.include_usage);
        assert_eq!(request.max_tokens, Some(300));
        assert_eq!(request.options.stop_sequences, ["done"]);
        assert_eq!(
            request.options.tool_choice,
            ToolChoice::Named("read".into())
        );
        assert!(request.options.serial_tools);
        assert_eq!(request.options.output_schema.unwrap()["type"], "object");
        let messages=anthropic::parse_request_value(json!({
            "model":"claude-test","messages":[],"tools":[{"name":"read"}],"tool_choice":{"type":"none"},
            "stop_sequences":["stop"],"max_tokens":20
        }),"scope".into(),None).unwrap();
        assert!(messages.tools.is_empty() && messages.options.tool_choice == ToolChoice::None);
        assert_eq!(messages.options.stop_sequences, ["stop"]);
        for bad in [
            json!({"max_output_tokens":0}),
            json!({"max_output_tokens":4294967296u64}),
            json!({"stop":[""]}),
            json!({"parallel_tool_calls":"false"}),
            json!({"tool_choice":"bad"}),
            json!({"text":{"format":{"type":"json_schema"}}}),
        ] {
            assert!(parse(bad.as_object().unwrap(), Protocol::Responses).is_err());
        }
    }
}
