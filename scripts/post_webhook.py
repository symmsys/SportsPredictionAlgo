
import argparse, requests, json

def post_text(webhook_url: str, text: str):
    headers = {'Content-Type':'application/json'}
    payload_slack = json.dumps({'text': text})
    r = requests.post(webhook_url, headers=headers, data=payload_slack, timeout=15)
    if r.status_code >= 400:
        payload_discord = json.dumps({'content': text})
        r = requests.post(webhook_url, headers=headers, data=payload_discord, timeout=15)
        r.raise_for_status()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--webhook_url', required=True); ap.add_argument('--summary_file', required=True)
    args = ap.parse_args()
    with open(args.summary_file,'r') as f: text = f.read().strip() or "No summary."
    post_text(args.webhook_url, text); print("Posted summary to webhook.")

if __name__ == '__main__': main()
