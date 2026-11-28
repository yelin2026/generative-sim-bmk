# Sourced by the tools/*.sh launchers: when a site file is in use (BMKGEN_SITE or ~/.config/bmkgen/site.yaml), export
# its values as the environment variables the scripts already read (BMKGEN_CONTAINER[_USER], BMKGEN_SIM, BMKGEN_P110,
# BMKGEN_MMDEV4, BMKGEN_DEVBOX_GPUS, BMKGEN_CTR_TO_WS, BMKGEN_GENIE_SIM; see bmkgen/sitecfg.py shell_env). Variables already set win.
# Without a site file nothing happens: the scripts keep their built-in defaults (= sites/maxinsights_ws.yaml).
#   . "$HERE/tools/site_env.sh"        (HERE = repo root)
if [ -n "${BMKGEN_SITE:-}" ] || [ -f "$HOME/.config/bmkgen/site.yaml" ]; then
  _bmk_py=${BMKGEN_PY:-}
  [ -n "$_bmk_py" ] || { [ -x "$HERE/.venv/bin/python" ] && _bmk_py="$HERE/.venv/bin/python"; } || true
  [ -n "$_bmk_py" ] || _bmk_py=python3
  if _bmk_env=$(cd "$HERE" && "$_bmk_py" -m bmkgen.sitecfg env 2>/dev/null); then
    while IFS= read -r _l; do
      _k=${_l#export }; _k=${_k%%=*}
      [ -n "${!_k:-}" ] || eval "$_l"
    done <<< "$_bmk_env"
  else
    echo "[site_env] could not read the site file (BMKGEN_SITE=${BMKGEN_SITE:-~/.config/bmkgen/site.yaml}); script defaults" >&2
  fi
  unset _bmk_py _bmk_env _l _k
fi
