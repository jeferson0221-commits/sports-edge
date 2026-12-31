"""Makes the folder that goes online. The web address is only known here, so it is never written in the repository.
Usage: python3 tools/build_site.py https://name.github.io/repo/ _site"""
import base64, os, plistlib, re, shutil, sys, uuid
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def main(url, out):
    if not re.fullmatch(r"https://[\w.-]+(/[\w.-]+)*/?", url): sys.exit("not a web address")
    url = url.rstrip("/") + "/"; shutil.rmtree(out, ignore_errors=True); shutil.copytree(os.path.join(ROOT, "site"), out, ignore=shutil.ignore_patterns("*.tmp", ".*")); open(os.path.join(out, ".nojekyll"), "w").close()
    u = lambda x: str(uuid.uuid5(uuid.NAMESPACE_URL, url + x)).upper(); icon = open(os.path.join(ROOT, "site", "icons", "icon-180.png"), "rb").read(); name = "Sports Edge"
    clip = {"PayloadType": "com.apple.webClip.managed", "PayloadVersion": 1, "PayloadIdentifier": "app.sports-edge.webclip.icon", "PayloadUUID": u("clip"), "PayloadDisplayName": name, "PayloadDescription": "Adds the Sports Edge icon to the Home Screen.",
            "Label": name, "URL": url, "Icon": icon, "FullScreen": True, "IsRemovable": True, "IgnoreManifestScope": True, "Precomposed": True}
    prof = {"PayloadType": "Configuration", "PayloadVersion": 1, "PayloadIdentifier": "app.sports-edge.webclip", "PayloadUUID": u("profile"), "PayloadDisplayName": name, "PayloadOrganization": name, "PayloadRemovalDisallowed": False,
            "PayloadDescription": "Adds one Home Screen icon that opens the Sports Edge website. It changes no other setting. To remove it, open Settings, General, VPN & Device Management.", "PayloadContent": [clip]}
    with open(os.path.join(out, "sports-edge.mobileconfig"), "wb") as f: plistlib.dump(prof, f)
    print("built", out, sum(len(f) for _, _, f in os.walk(out)), "files")
if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
