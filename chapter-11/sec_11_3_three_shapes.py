"""Section 11.3: one question, three providers. Builds the native request for each and, with --send, sends it.
    pip install openai anthropic google-genai
    python sec_11_3_three_shapes.py                                    # offline: shows what each SDK would send
    python sec_11_3_three_shapes.py --send openai <model>              # or anthropic / google; needs that provider's key"""
import json, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
SYSTEM, USER = "You explain tax notices in plain English.", "What is a demand notice?"

def ask_openai(client, model):
    r = client.responses.create(model=model, instructions=SYSTEM, input=USER, max_output_tokens=300, store=False)
    return r.output_text, r.usage.input_tokens, r.usage.output_tokens
def ask_anthropic(client, model):
    r = client.messages.create(model=model, max_tokens=300, system=SYSTEM, messages=[{"role": "user", "content": USER}])
    return "".join(b.text for b in r.content if b.type == "text"), r.usage.input_tokens, r.usage.output_tokens
def ask_google(client, model):
    r = client.interactions.create(model=model, system_instruction=SYSTEM, input=USER, generation_config={"max_output_tokens": 300}, store=False)
    return r.output_text, r.usage.total_input_tokens, r.usage.total_output_tokens

if __name__ == "__main__":
    import openai, anthropic
    from google import genai
    if "--send" in sys.argv:
        who, model = sys.argv[-2:]; print({"openai": lambda: ask_openai(openai.OpenAI(), model), "anthropic": lambda: ask_anthropic(anthropic.Anthropic(), model), "google": lambda: ask_google(genai.Client(), model)}[who]()); sys.exit()
    seen = []
    class Catch(BaseHTTPRequestHandler):                         # a local server that records each request and answers with an error
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"])); seen.append((self.path, json.loads(body)))
            self.send_response(400); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(b'{"error": {"message": "recorded", "type": "recorded"}}')
        def log_message(self, *a): pass
    srv = HTTPServer(("127.0.0.1", 0), Catch); url = f"http://127.0.0.1:{srv.server_port}"; threading.Thread(target=srv.serve_forever, daemon=True).start()
    for name, call in (("OpenAI", lambda: ask_openai(openai.OpenAI(api_key="x", base_url=url + "/v1", max_retries=0), "MODEL")),
                       ("Anthropic", lambda: ask_anthropic(anthropic.Anthropic(api_key="x", base_url=url, max_retries=0), "MODEL")),
                       ("Google", lambda: ask_google(genai.Client(api_key="x", http_options={"base_url": url}), "MODEL"))):
        n = len(seen)
        try: call()
        except Exception as e: err = f"{type(e).__name__}: {str(e)[:90]}"
        print(f"\n{name}  " + (f"POST {seen[n][0]}\n{json.dumps(seen[n][1], indent=1)}" if len(seen) > n else "no request captured: " + err))
