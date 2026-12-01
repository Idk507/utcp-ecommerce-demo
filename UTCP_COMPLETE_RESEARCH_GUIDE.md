# Universal Tool Calling Protocol (UTCP): End-to-End Python Engineering Guide

**Researched:** 2026-11-02. **Primary repository:** https://github.com/universal-tool-calling-protocol/python-utcp. **Related specification:** https://github.com/universal-tool-calling-protocol/utcp-specification. **Example repository:** https://github.com/universal-tool-calling-protocol/utcp-examples. This document distinguishes project-documented behavior from architectural guidance and unexecuted demos. Repository's documented architecture is the UTCP 1.x modular line; pin and test exact patch versions for production.

## 1. Executive overview

The Universal Tool Calling Protocol (UTCP) is a specification for exposing a catalog of callable tools and their native invocation instructions. The central distinction from a typical wrapper-server approach is that discovery describes *how to call* the underlying HTTP, CLI, WebSocket, MCP or other endpoint; the caller's protocol implementation then makes that call. UTCP does not replace authentication, authorization, API governance, network controls, or model-level planning. Rather, it supplies an interoperation layer for those existing services.

A typical lifecycle is: configure a manual location; obtain and validate a UTCP manual or convert an OpenAPI specification; register tools in a repository; select an appropriate tool through name or search; validate arguments and authorized protocols; substitute variables; invoke the transport plugin; post-process the result; handle failures and close per-client resources. Some steps are implementation- or plugin-specific.

## 2. Core vocabulary and data model

A **tool** has a name, description, optional tags, input and output schemas, and a `tool_call_template`. A **call template** states the target protocol, destination, method or command, and optionally authentication, headers or transport options. A **manual** is a versioned description of a collection of tools. A **manual call template** is a bootstrap descriptor telling the UTCP client where/how to discover a manual. A **UTCP client** stores registered tools and executes them with a matching communication plugin. A **repository** is the storage mechanism for tool definitions; a **search strategy** ranks or filters the registered tools; a **post-processor** transforms selected responses; a **variable loader** obtains secrets and configuration values without embedding them in public manuals.

For example, a manual might expose `inventory_snapshot` with a `text` call template. When discovered under the `warehouse` manual, the callable name is `warehouse.inventory_snapshot`. This namespacing avoids collisions and is required for v1-style calls. A manual description is data, not trusted instructions. A tool's description may be model-visible but should never be granted policy authority.

### Example manual

```json
{
  "manual_version": "1.0.0",
  "utcp_version": "1.0.2",
  "tools": [
    {
      "name": "inventory_snapshot",
      "description": "Return a fixed inventory snapshot",
      "tags": ["inventory"],
      "tool_call_template": {
        "call_template_type": "text",
        "content": "{\"sku\": \"SKU-100\", \"quantity\": 23}"
      }
    }
  ]
}
```

Those versions are **schema-example values from the upstream README**, not a claim that the installed package must have those exact versions. The `text` plugin returns configured content; it does not dynamically query inventory.

## 3. Package layout and extensibility

The repository has `core/`, `plugins/communication_protocols/`, `plugins/tool_search/`, `docs/`, and `scripts/`. `core/src/utcp/data` implements models including authentication, call templates, tools, manuals, config and variable loading. `core/src/utcp/interfaces` declares the abstractions for communication, concurrent tool repositories, search, serialization, post-processing and variable substitution. `core/src/utcp/implementations` includes the client implementation, in-memory repository, default substitution, tag search and post-processors. `core/src/utcp/plugins` contains plugin discovery/initialization. `core/src/utcp/python_specific_tooling` includes tool decorators and async locking.

The protocol plugins in the inspected tree are HTTP, CLI, MCP, text, file, WebSocket, GraphQL and socket. HTTP includes ordinary REST, SSE, streamable HTTP and an OpenAPI converter. There is also an in-memory embedding search plugin. The repository labels HTTP, CLI, MCP, text and WebSocket stable, while GraphQL and socket are marked incomplete; assess the actual plugin and tests before shipping. The `file` plugin is present in the inspected code tree even though omitted in the top-level README's feature table.

The plugin split matters for dependency hygiene and attack surface: install only what the application actually needs. For an HTTP-only application, `utcp` plus `utcp-http` is preferable to installing a shell-execution plugin for no reason.

## 4. Installation and development environment

For Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install "utcp>=1,<2" "utcp-http>=1,<2" "utcp-text>=1,<2"
```

For Linux/macOS use `python3 -m venv .venv` and `source .venv/bin/activate`. Extra plugins can be installed as needed: `utcp-cli`, `utcp-mcp`, `utcp-file`, `utcp-websocket`, and `utcp-in-mem-embeddings`. Verify the interpreter and versions with `python -m pip show utcp utcp-http utcp-text`; pin compatible exact versions and lock a dependency graph in production. To develop from source, upstream documents `pip install -e "core[dev]"` and `pip install -e plugins/communication_protocols/http` after cloning. The project uses package-specific builds/tests.

## 5. Core public client API and lifecycle

The inspected `core/src/utcp/utcp_client.py` exposes `UtcpClient.create(root_dir=None, config=None)` and the async methods `register_manual`, `register_manuals`, `deregister_manual`, `call_tool`, `call_tool_streaming`, `search_tools`, `get_required_variables_for_manual_and_tools`, `get_required_variables_for_registered_tool`, and `close`. `register_manuals` is documented as not preserving result order. The `search_tools(query, limit=10, any_of_tags_required=None)` interface selects relevant tools without requiring an LLM. Do not assume that every README example's convenience method is part of the abstract public interface; `search_tools` is explicitly defined.

Creation loads plugins via `ensure_plugins_initialized`, validates configuration, and constructs a client implementation. The core client config accepts a dict, config file path, or `UtcpClientConfig` object. Documented config fields are `variables`, `load_variables_from`, `tool_repository`, `tool_search_strategy`, `post_processing`, and `manual_call_templates`. The source documents the variable resolution order as direct config variables, configured variable loaders in sequence, then environment variables; check the exact substitution and namespacing implementation for sensitive deployment flows.

### Example of discovery and invocation

```python
import asyncio
import json
from utcp.utcp_client import UtcpClient

async def main() -> None:
    """Run UTCP discovery and invocation with a local inline manual."""
    manual = {"manual_version": "1.0.0", "utcp_version": "1.0.2", "tools": [
        {"name": "hello", "description": "Return a static greeting", "tags": ["demo"],
         "tool_call_template": {"call_template_type": "text", "content": "Hello from UTCP"}}
    ]}
    client = await UtcpClient.create(config={"manual_call_templates": [
        {"name": "example", "call_template_type": "text", "content": json.dumps(manual)}
    ]})
    try:
        tools = await client.search_tools("greeting")
        print([t.name for t in tools])
        print(await client.call_tool("example.hello", {}))
    finally:
        await client.close()

if __name__ == "__main__":
    asyncio.run(main())
```

**Runnable project:** use the accompanying `utcp_research_demo/` directory, whose `demo.py` and `requirements.txt` include diagnostics and cleanup. The demo was syntax-checked, but dependency installation/runtime integration could not be executed in this environment.

## 6. Communication protocols in detail

### 6.1 HTTP / REST

`utcp-http` supports GET, POST, PUT, PATCH and DELETE, API-key/basic/OAuth2 authentication, headers, body and header fields, URL path parameters, and JSON requests/responses. A discovery endpoint can publish a UTCP manual whose tools point to entirely separate API endpoints; the agent calls the endpoint directly after registration. Example bootstrap config:

```json
{"manual_call_templates": [{"name": "catalog", "call_template_type": "http", "url": "https://api.example.com/utcp", "http_method": "GET"}]}
```

That endpoint must actually return a valid UTCP manual or an OpenAPI document; registering an arbitrary business API endpoint is not enough to discover tools. Tool call templates can include path placeholders such as `https://api.example.com/items/{item_id}`. Use a narrow tool allowlist, validated schemas, short request timeouts and authenticated HTTPS in production.

### 6.2 HTTP streaming and SSE

An SSE call template uses `call_template_type: "sse"` and configures event type, reconnection and retry timeout. Streamable HTTP uses `call_template_type: "streamable_http"` and configures stream endpoint, HTTP method, content type, chunk size and timeout. The public client exposes `call_tool_streaming`, which returns an async generator; behavior depends on the selected protocol's streaming implementation. Handle cancellations, backpressure, maximum bytes, heartbeat timeouts and finalization explicitly. SSE and streamable HTTP are not the same transport, and v1 renamed the older `http_stream` designation to `streamable_http`.

### 6.3 CLI

The CLI plugin can run sequential shell commands; its documentation describes Windows PowerShell and Unix shell support, persistent working-directory state during a command sequence, placeholders using `UTCP_ARG_<name>_UTCP_END`, and references such as `$CMD_0_OUTPUT`. It is unusually high risk in an AI-agent setting. Treat arbitrary shell commands and commands learned from a remote manual as code execution. Use fixed commands, approval gates, sandboxed OS identity, egress controls, read-only filesystems and timeouts. Do not make a CLI transport available merely because it is installed.

### 6.4 MCP interoperability

The MCP plugin discovers tools from existing stdio or HTTP MCP servers, and calls them through the UTCP interface. Example configuration:

```json
{"manual_call_templates":[{"name":"legacy","call_template_type":"mcp","config":{"mcpServers":{"tools":{"command":"python","args":["-m","my_mcp_server"]}}}}]}
```

MCP sessions and child processes belong to a particular UTCP client when the plugin uses its factory registration. Child stderr is suppressed by default and can be exposed for debugging using `UTCP_MCP_CHILD_STDERR=inherit`; avoid doing so indiscriminately with sensitive logs. Distinguish MCP servers' transport/session/authentication semantics from native HTTP tool calls.

### 6.5 Text and file plugins

`utcp-text` parses inline JSON/YAML tool manuals or OpenAPI content, and can return content directly. `utcp-file` is distinct: it loads manuals from local files or returns the entire text of a configured file. File execution does not use tool arguments according to its README. Restrict file paths and use immutable sample data when experimenting; do not let untrusted tool definitions refer to local credentials or user documents.

### 6.6 WebSocket

`utcp-websocket` supports real-time bidirectional connections, with per-client protocol instances for connection ownership and teardown. Treat reconnects, message correlation, token lifetime, output bounding and connection-per-tenant limits as deployment decisions. Verify precise schema details from its plugin README/source before customizing configurations.

### 6.7 GraphQL and raw sockets

The tree includes a `gql` plugin and TCP/UDP `socket` plugin, with `INCOMPLETE` markers. They demonstrate protocol extensibility but are not a responsible default production dependency absent further testing. The fact that plugin source code exists is not proof of feature completeness or security support.

## 7. OpenAPI ingestion and conversion

OpenAPI can be translated into tool definitions without modifying an existing REST service. The repository includes `utcp_http.openapi_converter.OpenApiConverter` and documents converting OpenAPI 2.0/3.0 JSON/YAML specifications. Automatic ingestion can be triggered through a client manual call template pointing at an OpenAPI document. Distinguish **discovery authentication**, used to fetch the manual or specification, from **tool authentication** (`auth_tools`) used by converted protected operations. Conversion is not a policy approval: an enormous OpenAPI document may expose destructive methods, huge parameter schemas or sensitive endpoints. Always filter generated tools, honor authorization scopes, and validate server URLs.

A source-supported converter pattern is:

```python
from utcp_http.openapi_converter import OpenApiConverter

# Given a trusted OpenAPI dict:
manual = OpenApiConverter(openapi_spec).convert()
print(len(manual.tools))
```

There are examples in some plugin README files with differing converter invocation signatures; for an actual implementation, verify the installed package's signature or use the explicitly documented client automatic-ingestion path rather than mixing examples from different releases.

## 8. Search, repositories, embeddings and post-processing

The default strategy is `tag_and_description_word_match` in the 1.x migration documentation. It is low cost and requires no vector database, though paraphrases can be difficult. The repository also has an `utcp-in-mem-embeddings` plugin which registers an embedding-based tool search strategy via package entry points. Its README describes an optional `sentence-transformers`/PyTorch installation with `all-MiniLM-L6-v2`, and a character-frequency fallback when those dependencies are absent. In-memory embeddings are a practical prototype; for a very large or frequently changing catalog, benchmark memory use and consider a versioned external index as an application-level extension.

`InMemToolRepository` stores tools in memory. The core extension points permit custom concurrent repositories and tool-search strategies. Model-driven selection should not directly select every discovered endpoint: first filter by tenant, permissions, allowed protocols and side-effect classification; then rank by semantic relevance. Store concise tool schemas and describe expected response semantics in retrieval metadata. The source includes `filter_dict` and `limit_strings` post-processing implementations, useful for controlling token budgets and preventing unnecessary data disclosure. Filtering output is not authorization and must not replace server-side field-level permissions.

## 9. Auth, variables and lifecycle ownership

The source contains API-key, Basic and OAuth2 authentication models. OAuth2 access tokens, API keys and provider secrets should be resolved from environment variables or a secret manager at runtime, not committed to manuals. Namespace-sensitive variable substitution exists; the 1.0 migration notes transformation of manual names when generating variable keys, e.g., underscores doubled within the namespace.

The plugin registry has two ownership models. `register_communication_protocol` registers a **shared process-wide instance**; any state it retains may be shared across clients. `register_communication_protocol_factory` registers a factory, giving each client owned protocol state and teardown. The documented v1 design uses factories for MCP and WebSocket; HTTP, SSE and streamable HTTP are shared instances with OAuth caching. The core is explicit that `client.close()` shuts down owned instances, even if some close operations fail, and aggregates failures using `UtcpProtocolCloseError`. Factory-based creation is essential when a connection, child process or session must be tenant-scoped. For shared caches, verify tenant and credential isolation; sharing cache infrastructure is not permission to share tokens across identities.

## 10. Security architecture and threat model

UTCP reduces wrapper infrastructure, but it does not eliminate execution risk. The highest-priority threats are malicious or compromised manuals, tool-description prompt injection, SSRF from arbitrary endpoint descriptions, redirect-to-loopback attempts, credential exfiltration, unsafe shell execution, excessive API privileges, destructive tool side effects, accidental cross-tenant data leakage, and data returned by an untrusted API.

The HTTP plugin README documents specific protections: ordinary outbound HTTP requests require HTTPS, except plain HTTP to a literal loopback host for local development; remote manuals/specifications must not point back at loopback hosts or local OAuth token URLs; redirected requests cannot cross from remote destinations into loopback; and runtime-resolved destinations cannot obtain the local-dev exemption by supplying loopback as an argument when the template did not literally specify it. These are valuable safeguards, not comprehensive prevention of arbitrary SSRF or egress abuse. Enforce your own approved destination hostnames, DNS/IP policies, TLS verification, redirects policy and outbound proxy/firewall controls.

Use an externally controlled policy engine for allowed providers/tools/methods, data classifications and per-user scopes. A useful pattern is read-only tools by default; explicit approval for POST/PATCH/DELETE, shell commands and financial or customer-facing operations; request idempotency keys; and human-visible summaries. Reject manuals not from trusted publishers and verify version/checksum where possible. Process content returned from tools as untrusted data and never let it override system or developer policies. Include tenant ID, actor ID, manual hash, tool identity, approval record and trace ID in an immutable audit event. Never log secret values, full tokens, or sensitive payloads.

## 11. Production reference architecture

The execution path can be: user → API gateway (OIDC identity, quotas, rate limiting) → planner/agent (LLM with tool selection) → policy service (tenant/RBAC/ABAC, approval rules) → UTCP client (trusted manuals, search, allowlisted protocol plugins, auth substitution) → native tool endpoint → validated response → summarizer → user. A signed manual registry and audit store are optional but useful at enterprise scale. Keep catalogs versioned; deploy multiple stateless agent workers behind a load balancer; use a secrets manager and private service connectivity; define bounded concurrency and retry budgets per destination; and keep long-running sessions scoped to a worker or durable session manager.

Observability should include OpenTelemetry spans for `manual.discover`, `tools.search`, `tool.authorize`, `tool.invoke` and `tool.postprocess`, with request duration, per-protocol success/error rate, tool cardinality, prompt/response token count, payload size, cache-hit rate, timeouts, and tool-selection accuracy. The library's existence does not guarantee it emits these spans automatically: instrument the integration layer. For POST operations, use idempotency keys and avoid blind retries; for read-only GET operations, use capped exponential backoff with jitter and a circuit breaker. Separate network failures, schema failures, auth failures, policy denials and model-planning failures in dashboards.

## 12. Demonstration A: zero-credential local tool

The packaged project under `utcp_research_demo/` creates a UTCP text manual for `warehouse.inventory_snapshot`, initializes `UtcpClient`, calls `search_tools`, invokes the namespaced tool, prints the result and closes resources. It needs only Python and `utcp`/`utcp-text`. There is no Docker, external server, model credential, or database. Run `python demo.py` after installing `requirements.txt`. The installed SDK may parse the text result as structured JSON or return it as a string, so inspect the concrete response before integrating downstream; the code uses `default=str` to print either form.

## 13. Demonstration B: integrate an actual service

For a live REST service, publish a `GET /utcp` discovery document describing `GET /api/inventory/{sku}` and its input/output schemas. Configure a UTCP client using a manual call template with `call_template_type="http"`, a trusted discovery URL and `allowed_communication_protocols=["http"]`. After `UtcpClient.create`, search for `inventory` and invoke the exact namespaced tool name returned by the manual. The actual API must handle authentication and validate SKU values itself. Prefer HTTPS outside literal loopback. Use FastAPI's generated `/openapi.json` as an alternative discovery document, but verify converted tool names by inspecting the generated catalog rather than hardcoding names inferred from paths.

A practical multi-agent extension has a planner propose a target task, an inventory agent discover and call read-only inventory tools, an evaluator validate tool arguments and outputs against policy and JSON Schema, and a final agent present a grounded summary. UTCP orchestrates **tool execution**, not the multi-agent state machine; implement orchestration separately using an application framework such as LangGraph or custom async Python. Azure OpenAI can provide model inference without giving it raw network or shell permissions: the application supplies the restricted tool schemas and makes UTCP calls only after policy checks.

## 14. UTCP versus alternative integration approaches

A hand-written Python HTTP client is simplest for a small stable set of APIs and offers maximum control, but requires manual catalog/adapter maintenance. OpenAPI function-calling adapters can already expose HTTP operations to an agent; UTCP formalizes multi-protocol tool descriptions and plugin-based invocation. MCP has a mature server/client abstraction and is suitable for managed tool sessions and middleware governance; UTCP can incorporate MCP servers while allowing native calls to HTTP and other tools. UTCP removes some proxy overhead **when** a proxy would otherwise be necessary; there is no universal speedup or security advantage. The security ownership shifts toward the client, policy layer and native services.

## 15. Migration from UTCP 0.x

The upstream README documents the following breaking changes at 1.0: package split into `utcp` core and plugins, direct `manual_call_templates` instead of `providers_file_path`, `provider` replaced by `call_template`, `provider_type` replaced by `call_template_type`, `http_stream` renamed `streamable_http`, tool names changed to `manual.tool`, and a different default search strategy. Old module imports for HTTP transports migrate to plugin-specific modules such as `utcp_http.http_call_template.HttpCallTemplate`. Variable namespacing rules changed as well. Plan a contract-test suite across every registration, template, authentication and tool invocation before upgrading.

## 16. Extending the SDK

Custom protocol plugins implement the communication protocol interface and register either a process-wide instance (only when state is safely shared) or a factory (preferred for connection/session-specific state). Custom search strategies implement the tool-search strategy interface and register via the plugin-discovery mechanism. Custom repositories must support concurrent modifications and stable tool names. Treat serialization and Pydantic validation as part of the protocol boundary and preserve compatibility with the manual model. Write tests for registration, permission checks, concurrent use, client close, partial initialization failures, cancellation, URL manipulation and malicious inputs. Do not assume plugin loading is equivalent to trust: only install reviewed packages.

## 17. Testing and performance evaluation

Upstream documents `python -m pytest`, `python -m pytest core/tests/`, `python -m pytest plugins/communication_protocols/http/tests/ -v`, and `python -m pytest --cov=utcp --cov-report=xml`. The repository has specific HTTP security tests covering redirects, loopback, authentication and OpenAPI conversion; MCP tests for transport/session concurrency and OAuth security; CLI security tests; and tests for embeddings strategy. For your own system, benchmark end-to-end discovery startup, median/P95/P99 invocation latency, connection reuse, memory per client/tenant, schema conversion, search recall and false-positive rate, token consumption, and permission denials. Keep discovery and invocation latencies separate to avoid misleading comparison with MCP or direct API SDKs.

## 18. Troubleshooting

If no tools are found, verify the manual URL or inline content actually contains a valid UTCP manual or a supported OpenAPI specification; check plugin installation and model-version compatibility. If a tool name is unrecognized, inspect namespacing, usually `manual.tool`. If a call fails, validate required input names, URL path placeholders, authentication values, allowed protocol restrictions and network policy. If `http://` fails to a remote host, use HTTPS; loopback HTTP is intentionally special-cased. If an MCP stdio process hangs, validate its launch command, timeout and stderr diagnostic switch. If a CLI call appears unsafe or blocked, do not disable policy to make the demo pass—start with a read-only local tool. When using auto-converted OpenAPI, examine each generated operation before exposing it to a model.

## 19. Architectural recommendation

For an enterprise agentic RAG or analytics application, begin with the core and HTTP plugins, ingest OpenAPI for read-only data retrieval, filter tools by tenant and scope before semantic ranking, and instrument each native call. Keep model planning separate from tool authorization. Add MCP interoperability for existing servers; avoid CLI and incomplete transports in the initial deployment. Add a versioned manual registry and CI security tests when tool count grows. Use bounded tool-context generation and output post-processing to limit LLM token expense. In a later stage, evaluate the embedding search plugin against keyword search using real user task metrics, rather than presuming vectors are automatically better.

## 20. Sources and verification scope

Primary: [python-utcp repository](https://github.com/universal-tool-calling-protocol/python-utcp), [root README](https://github.com/universal-tool-calling-protocol/python-utcp/blob/main/README.md), [public client interface](https://github.com/universal-tool-calling-protocol/python-utcp/blob/main/core/src/utcp/utcp_client.py), [client configuration](https://github.com/universal-tool-calling-protocol/python-utcp/blob/main/core/src/utcp/data/utcp_client_config.py), [HTTP plugin](https://github.com/universal-tool-calling-protocol/python-utcp/blob/main/plugins/communication_protocols/http/README.md), [MCP plugin](https://github.com/universal-tool-calling-protocol/python-utcp/blob/main/plugins/communication_protocols/mcp/README.md), [text plugin](https://github.com/universal-tool-calling-protocol/python-utcp/blob/main/plugins/communication_protocols/text/README.md), [file plugin](https://github.com/universal-tool-calling-protocol/python-utcp/blob/main/plugins/communication_protocols/file/README.md), [embedding search plugin](https://github.com/universal-tool-calling-protocol/python-utcp/blob/main/plugins/tool_search/in_mem_embeddings/README.md), [OpenAPI ingestion](https://github.com/universal-tool-calling-protocol/python-utcp/blob/main/docs/openapi-ingestion.md), [specification](https://github.com/universal-tool-calling-protocol/utcp-specification), and [official examples](https://github.com/universal-tool-calling-protocol/utcp-examples). The linked repository was inspected through connected GitHub metadata, its recursive tree, selected README files and public interface source. This is a detailed engineering guide, not an exhaustive line-by-line audit of every source file, release or test. The accompanying demo was syntactically compiled but **not executed against an installed UTCP SDK** because package installation/network access was unavailable inside the artifact runtime.
