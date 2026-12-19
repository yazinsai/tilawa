// The app shares the demo's mushaf (web/frontend/src) and its data (web/frontend/public): `@tilawa-web/...` and
// `@tilawa-data/...` resolve there, and Metro watches that folder.
const path = require('node:path');
const { getDefaultConfig } = require('expo/metro-config');

const web = path.resolve(__dirname, '../web/frontend');
const config = getDefaultConfig(__dirname);
config.watchFolders = [web];
config.resolver.assetExts.push('txt');
const roots = { '@tilawa-web/': path.join(web, 'src/'), '@tilawa-data/': path.join(web, 'public/') };
const resolve = config.resolver.resolveRequest;
config.resolver.resolveRequest = (context, name, platform) => {
  for (const [prefix, dir] of Object.entries(roots))
    if (name.startsWith(prefix)) return context.resolveRequest(context, dir + name.slice(prefix.length), platform);
  return (resolve ?? context.resolveRequest)(context, name, platform);
};
module.exports = config;
