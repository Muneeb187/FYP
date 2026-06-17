## TODO
- [ ] Inspect current authentication/routing in `src/web_app.py`
- [x] Implement user routes: `/user`, `/user/login`, `/user/signup`, `/user/logout`

- [ ] Add user login/signup templates (render_template_string blocks)
- [ ] Enforce access rules: `/admin` admin-only, user dashboard requires login(role=user)
- [x] Update `/` redirect behavior:
  - [x] admin -> `/admin`
  - [x] user -> `/user`
  - [x] guest -> `/user/login`

- [ ] Update existing dashboard page links to point users appropriately (Admin link only for admins already)
- [ ] Run quick sanity test by starting Flask and trying admin/user flows

