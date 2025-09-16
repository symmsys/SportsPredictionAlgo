
import argparse, smtplib, ssl, mimetypes, os
from email.message import EmailMessage

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', required=True); ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--user', required=True); ap.add_argument('--password', required=True)
    ap.add_argument('--from_addr', required=True); ap.add_argument('--to_addr', required=True)
    ap.add_argument('--subject', default='EPL predictions'); ap.add_argument('--body', default='See attached.')
    ap.add_argument('--attach', required=True)
    args = ap.parse_args()
    if not os.path.exists(args.attach): raise SystemExit(f"Attachment not found: {args.attach}")
    msg = EmailMessage(); msg['From']=args.from_addr; msg['To']=args.to_addr; msg['Subject']=args.subject; msg.set_content(args.body)
    ctype, enc = mimetypes.guess_type(args.attach); 
    if ctype is None or enc is not None: ctype = 'application/octet-stream'
    maintype, subtype = ctype.split('/',1)
    with open(args.attach, 'rb') as f: msg.add_attachment(f.read(), maintype=maintype, subtype=subtype, filename=os.path.basename(args.attach))
    ctx = ssl.create_default_context()
    with smtplib.SMTP_SSL(args.host, args.port, context=ctx) as s:
        s.login(args.user, args.password); s.send_message(msg)
    print("Email sent.")
if __name__ == '__main__': main()
