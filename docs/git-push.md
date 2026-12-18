# Update the EXISTING repository without discarding history

Do not run git init in this extracted folder and force-push to the existing remote.

1. Clone your original GitHub repository into a separate directory, if you do not already have your local clone. Verify git remote -v and git status. Save your current uncommitted changes before proceeding.
2. Create a branch: git switch -c feature/dermavision-ai
3. Open both folders in File Explorer/Antigravity. Merge the new Skin_Cancer code into the existing repository checkout; do not overwrite the .git directory. Review each conflict. Original models/, data/, images/ and skin1.csv are present. If you restored real LFS weights in the clone, DO NOT overwrite them with the pointer files from the new ZIP. Keep the existing .gitattributes/LFS tracking and resolve differences deliberately.
4. The supplied .gitignore excludes newly added data/images, not already tracked files. Review original tracked assets for licensing and privacy before publishing. If you want to remove obsolete root Flask assets, do so deliberately after the archived implementation and replacement have been reviewed.
5. Install dependencies, run tests and build frontend. Review git status, git diff, staged content and secret checks. Never stage .env, runtime, private images, node_modules or large new weights. Consider Git LFS for approved public model artifacts.
6. Stage specific intended code files. Use git diff --cached --stat and review changes.
7. git commit -m "Upgrade skin lesion research platform with React, FastAPI and explainable AI"
8. git push -u origin feature/dermavision-ai
9. Review the pull request and Render auto-deploy settings before merging. This delivery did not create a commit or push anything.
